import importlib.util
import numpy as np
import pandas as pd
from pathlib import Path

# Change this variable to run different experiments
experiment = "fast_60"  # fast_30, fast_60, slow_30, slow_60

# Fixed BEFORE looking at any results: 2,000 random February requests, seed 42
# Use a small number (e.g. 100) first as a smoke test
sample_size = 2000
random_seed = 42

charger_type, horizon = experiment.split("_")
horizon = int(horizon)
results_folder = Path("outputs/results")

# File 16's name starts with a number, so a normal "import" does not work.
# importlib loads it as a module; its demo does not run because of its __main__ check.
spec = importlib.util.spec_from_file_location("redirection", "code/16_charger_redirection.py")
redirection = importlib.util.module_from_spec(spec)
spec.loader.exec_module(redirection)

steps_ahead = horizon // 5
print("\nExperiment:", experiment)

# Core-only resources (model, scaling, core pool) are loaded once
core = redirection.load_resources(charger_type, horizon, False)

# Core + extended uses the SAME model, timelines and prediction cache; only the candidate pool differs
extended_list = redirection.get_extended_stations(charger_type, core["pool"].index.tolist())
extended_pool = extended_list[["station_id", "longitude", "latitude", "capacity"]].copy()
extended_pool["pool"] = "extended"
with_extended = dict(core)
with_extended["pool"] = pd.concat([core["pool"].reset_index(), extended_pool], ignore_index=True).set_index("station_id")

print("Core stations:", len(core["pool"]))
print("Qualified extended stations:", len(extended_pool))

# Every February time whose target is still inside February
first_position = redirection.grid_position("2023-02-01 00:00")
last_position = redirection.grid_length - 1 - steps_ahead

# A request is possible when the original station has 12 valid readings ending at that time.
# This uses only the past, never the future outcome, so it does not favour any method.
possible_requests = []
for station in core["pool"].index:
    idle, busy = redirection.get_timeline(core, station)
    valid = (~np.isnan(idle) & ~np.isnan(busy)).astype(int)
    # np.convolve with twelve 1s counts the valid readings in each 12-reading window
    window_counts = np.convolve(valid, np.ones(redirection.sequence_length, dtype=int), mode="full")[:len(valid)]
    for position in range(first_position, last_position + 1):
        if window_counts[position] == redirection.sequence_length:
            possible_requests.append((station, position))

print("Possible February requests:", len(possible_requests))

rng = np.random.default_rng(random_seed)
chosen = rng.choice(len(possible_requests), size=min(sample_size, len(possible_requests)), replace=False)
requests = [possible_requests[i] for i in sorted(chosen)]
print("Sampled requests:", len(requests))


# Actual availability at the target time; NaN means it cannot be checked (never treated as 0)
def actual_idle(station, position):
    return float(redirection.get_timeline(core, station)[0][position + steps_ahead])


methods = [
    ("no_redirection", None, "core"),
    ("persistence", core, "core"),
    ("ml", core, "core"),
    ("ml", with_extended, "core_plus_extended")
]

rows = []
for number, (station, position) in enumerate(requests):
    current_time = redirection.grid_times[position]
    original_actual = actual_idle(station, position)
    for method, resources, pool_name in methods:
        if method == "no_redirection":
            result = {"model_used": "none", "current_idle": float(redirection.get_timeline(core, station)[0][position]), "predicted_idle": None, "redirection_required": False, "status": "keep original station", "recommended_station_id": None, "recommended_predicted_idle": None, "distance_km": None}
        else:
            # The recommendation is made first, using only data up to current_time
            result = redirection.recommend(resources, station, current_time, method)
        redirected = result["status"] == "redirect"
        final_station = result["recommended_station_id"] if redirected else station
        # Only now is the actual future availability looked up
        final_actual = actual_idle(final_station, position)
        if np.isnan(final_actual):
            outcome = "unverifiable"
            success = None
        else:
            success = final_actual >= 1
            outcome = "success" if success else "no_free_charger"
        rows.append({
            "experiment": experiment,
            "station_id": station,
            "current_time": current_time,
            "target_time": current_time + pd.Timedelta(minutes=horizon),
            "charger_type": charger_type,
            "horizon": horizon,
            "method": method,
            "model_used": result["model_used"],
            "candidate_pool": pool_name,
            "original_current_idle": result["current_idle"],
            "original_predicted_idle": result["predicted_idle"],
            "original_actual_idle": original_actual,
            "redirection_required": result["redirection_required"],
            "decision": result["status"],
            "recommended_station_id": result["recommended_station_id"],
            "recommended_predicted_idle": result["recommended_predicted_idle"],
            "recommended_actual_idle": final_actual if redirected else None,
            "distance_km": result["distance_km"],
            "final_station_id": final_station,
            "final_actual_idle": final_actual,
            "success": success,
            "outcome_status": outcome
        })
    if (number + 1) % 200 == 0:
        print("Evaluated", number + 1, "of", len(requests), "requests")

results = pd.DataFrame(rows)
results.to_csv(results_folder / ("redirection_" + experiment + "_results.csv"), index=False)
print("Detailed results saved:", len(results), "rows")


# Percentage with a safe zero denominator
def percent(part, whole):
    if whole == 0:
        return None
    return round(part / whole * 100, 2)


# Requests whose final outcome can be checked for EVERY method (a strictly common comparison)
results["request_key"] = results["station_id"].astype(str) + " " + results["current_time"].astype(str)
unverifiable_keys = set(results.loc[results["outcome_status"] == "unverifiable", "request_key"])
common = results[~results["request_key"].isin(unverifiable_keys)]

summary_rows = []
for method, resources, pool_name in methods:
    data = results[(results["method"] == method) & (results["candidate_pool"] == pool_name)]
    verifiable = data[data["outcome_status"] != "unverifiable"]
    successes = (verifiable["success"] == True).sum()
    redirected = data[data["decision"] == "redirect"]
    redirected_verifiable = redirected[redirected["outcome_status"] != "unverifiable"]
    redirect_successes = (redirected_verifiable["success"] == True).sum()
    required = data[data["redirection_required"] == True]
    no_alternative = required[required["decision"] != "redirect"]
    # Cases that need the ORIGINAL station's actual value
    original_known = data[data["original_actual_idle"].notna()]
    unnecessary = ((original_known["decision"] == "redirect") & (original_known["original_actual_idle"] >= 1)).sum()
    missed = ((original_known["redirection_required"] == False) & (original_known["original_actual_idle"] < 1)).sum()
    rescued = ((original_known["original_actual_idle"] < 1) & (original_known["decision"] == "redirect") & (original_known["final_actual_idle"] >= 1)).sum()
    # Retrospective view: only requests where the original station really ended up full
    original_full = verifiable[verifiable["original_actual_idle"] < 1]
    common_data = common[(common["method"] == method) & (common["candidate_pool"] == pool_name)]
    summary_rows.append({
        "experiment": experiment,
        "method": method,
        "candidate_pool": pool_name,
        "requests": len(data),
        "verifiable_requests": len(verifiable),
        "unverifiable_requests": len(data) - len(verifiable),
        "successful_requests": successes,
        "overall_success_rate": percent(successes, len(verifiable)),
        "common_requests": len(common_data),
        "common_success_rate": percent((common_data["success"] == True).sum(), len(common_data)),
        "redirections": len(redirected),
        "redirection_rate": percent(len(redirected), len(data)),
        "verifiable_redirections": len(redirected_verifiable),
        "successful_redirections": redirect_successes,
        "redirection_success_rate": percent(redirect_successes, len(redirected_verifiable)),
        "redirection_required": len(required),
        "no_alternative_found": len(no_alternative),
        "no_alternative_rate": percent(len(no_alternative), len(required)),
        "mean_distance_km": round(redirected["distance_km"].mean(), 2) if len(redirected) > 0 else None,
        "median_distance_km": round(redirected["distance_km"].median(), 2) if len(redirected) > 0 else None,
        "max_distance_km": round(redirected["distance_km"].max(), 2) if len(redirected) > 0 else None,
        "unnecessary_redirections": unnecessary,
        "missed_redirections": missed,
        "rescued_requests": rescued,
        "original_full_requests": len(original_full),
        "success_rate_when_original_full": percent((original_full["success"] == True).sum(), len(original_full))
    })

summary = pd.DataFrame(summary_rows)

# Keep one summary file for all four experiments: replace only this experiment's rows
summary_path = results_folder / "redirection_summary.csv"
if summary_path.exists():
    old_summary = pd.read_csv(summary_path)
    summary = pd.concat([old_summary[old_summary["experiment"] != experiment], summary], ignore_index=True)
summary.to_csv(summary_path, index=False)

print("\nRedirection evaluation:", experiment)
print(summary[summary["experiment"] == experiment][["method", "candidate_pool", "verifiable_requests", "overall_success_rate", "common_success_rate", "redirection_rate", "redirection_success_rate", "no_alternative_rate", "mean_distance_km", "unnecessary_redirections", "missed_redirections", "rescued_requests", "success_rate_when_original_full"]].to_string(index=False))
print("\nResults saved successfully!")
