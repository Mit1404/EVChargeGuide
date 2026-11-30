import math
import numpy as np
import pandas as pd
import tensorflow as tf
from pathlib import Path
from tensorflow.keras.models import load_model, Model
from tensorflow.keras.layers import Input, Lambda, Permute, Dense, Embedding
from tensorflow.keras.layers import MultiHeadAttention, LayerNormalization, Dropout, Add, Flatten

# Example request (change these to try different cases)
station_id = 1006
current_time = "2023-02-10 10:00"
charger_type = "slow"  # fast or slow
horizon = 30  # 30 or 60 minutes
use_extended = True  # True = also consider qualified extended stations

raw_folder = "data/raw/20220901-20230228_station-raw/"
results_folder = Path("outputs/results")

# Recommendation settings (fixed BEFORE any February evaluation)
search_radius_km = 5  # same radius as the File 06 coverage analysis
availability_threshold = 0.5  # rounded prediction >= 1 charger, same scale as persistence
batch_size = 512

# Model per charger type, chosen by January VALIDATION MAE (never February):
# fast: PatchTST best (fast_30 0.694, fast_60 1.003)
# slow: TCN best (slow_30 0.207, slow_60 0.336); PatchTST only matched persistence on slow
model_choice = {"fast": "patchtst", "slow": "tcn"}

# Same input as File 12 / File 14
sequence_length = 12
feature_columns = [
    "current_idle",
    "current_busy",
    "capacity",
    "hour",
    "minute",
    "day_of_week",
    "idle_same_time_yesterday",
    "idle_same_time_last_week"
]

# Every station is stored on the same 5-minute grid: position 0 = 2022-09-01 00:00
grid_start = pd.Timestamp("2022-09-01 00:00:00")
grid_times = pd.date_range(grid_start, "2023-02-28 23:55:00", freq="5min")
grid_length = len(grid_times)
grid_hour = grid_times.hour.to_numpy()
grid_minute = grid_times.minute.to_numpy()
grid_day_of_week = grid_times.day_of_week.to_numpy()

# Extended stations are judged only on data BEFORE February (no test-month leakage)
qualification_end = pd.Timestamp("2023-02-01")
useful_run_rows = 7 * 288  # 7 unbroken days, same rule as File 06

station_info = pd.read_csv(raw_folder + "station_information.csv")
bad_hours = pd.to_datetime(pd.read_csv(results_folder / "bad_hours.csv")["hour"])


# Straight-line distance in km (haversine), same as File 06. Not driving distance.
def distance_km(lat1, lon1, lat2, lon2):
    lat1 = math.radians(lat1)
    lon1 = math.radians(lon1)
    lat2 = math.radians(lat2)
    lon2 = math.radians(lon2)
    a = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * math.asin(math.sqrt(a))


# Convert a timestamp to its position on the 5-minute grid
def grid_position(time):
    return int((pd.Timestamp(time) - grid_start) / pd.Timedelta(minutes=5))


# Read one station's raw file and put its idle/busy values on the grid
# The 204 bad hours are blanked exactly like File 05; missing readings stay NaN (never filled)
def load_timeline(station, charger_type):
    idle_column = charger_type + "_idle"
    busy_column = charger_type + "_busy"
    df = pd.read_csv(raw_folder + "charge_5min/" + str(station) + ".csv", usecols=["time", idle_column, busy_column])
    df["time"] = pd.to_datetime(df["time"])
    bad_rows = df["time"].dt.floor("h").isin(bad_hours)
    df.loc[bad_rows, [idle_column, busy_column]] = np.nan
    positions = ((df["time"] - grid_start) / pd.Timedelta(minutes=5)).astype(int).to_numpy()
    keep = (positions >= 0) & (positions < grid_length)
    idle = np.full(grid_length, np.nan, dtype="float32")
    busy = np.full(grid_length, np.nan, dtype="float32")
    idle[positions[keep]] = df[idle_column].to_numpy()[keep]
    busy[positions[keep]] = df[busy_column].to_numpy()[keep]
    return idle, busy


# Same File 04 checks, copied from File 06
def check_type_match(df, expected_fast, expected_slow):
    fast_busy_values = df["fast_busy"].tolist()
    fast_idle_values = df["fast_idle"].tolist()
    slow_busy_values = df["slow_busy"].tolist()
    slow_idle_values = df["slow_idle"].tolist()
    for i in range(len(df)):
        if pd.notna(fast_busy_values[i]) and pd.notna(fast_idle_values[i]):
            if fast_busy_values[i] + fast_idle_values[i] != expected_fast:
                return False
        if pd.notna(slow_busy_values[i]) and pd.notna(slow_idle_values[i]):
            if slow_busy_values[i] + slow_idle_values[i] != expected_slow:
                return False
    return True


def check_stuck_percent(values):
    previous_value = None
    current_run = 0
    stuck_rows = 0
    for value in values:
        if pd.isna(value):
            if current_run >= 288:
                stuck_rows = stuck_rows + current_run
            current_run = 0
            previous_value = None
        else:
            if previous_value is not None and value == previous_value:
                current_run = current_run + 1
            else:
                if current_run >= 288:
                    stuck_rows = stuck_rows + current_run
                current_run = 1
            previous_value = value
    if current_run >= 288:
        stuck_rows = stuck_rows + current_run
    valid_rows = 0
    for value in values:
        if pd.notna(value):
            valid_rows = valid_rows + 1
    if valid_rows > 0:
        return stuck_rows / valid_rows * 100
    return 100


def longest_valid_run(values):
    longest = 0
    current = 0
    for value in values:
        if pd.notna(value):
            current = current + 1
            longest = max(longest, current)
        else:
            current = 0
    return longest


# Extended stations: not in the core list for this type, but passing the File 04 / File 06 rules
# using September-January data only. Saved to a CSV so this slow check runs once per type.
def get_extended_stations(charger_type, core_ids):
    output_path = results_folder / ("redirection_extended_" + charger_type + "_stations.csv")
    if output_path.exists():
        return pd.read_csv(output_path)
    count_column = charger_type + "_count"
    idle_column = charger_type + "_idle"
    candidates = station_info[(station_info[count_column] > 0) & (~station_info["station_id"].isin(core_ids))]
    candidates = candidates.dropna(subset=["longitude", "latitude"])
    print("Checking", len(candidates), "possible extended", charger_type, "stations (one-time, saved afterwards)...")
    rows = []
    for station in candidates["station_id"].tolist():
        info = candidates[candidates["station_id"] == station]
        df = pd.read_csv(raw_folder + "charge_5min/" + str(station) + ".csv")
        df["time"] = pd.to_datetime(df["time"])
        df = df[df["time"] < qualification_end].sort_values("time").reset_index(drop=True)
        type_match = check_type_match(df, int(info["fast_count"].values[0]), int(info["slow_count"].values[0]))
        stuck_percent = check_stuck_percent(df[idle_column].tolist())
        df.loc[df["time"].dt.floor("h").isin(bad_hours), idle_column] = np.nan
        longest_run = longest_valid_run(df[idle_column].tolist())
        if type_match and stuck_percent <= 50 and longest_run >= useful_run_rows:
            rows.append({
                "station_id": station,
                "longitude": info["longitude"].values[0],
                "latitude": info["latitude"].values[0],
                "capacity": int(info[count_column].values[0]),
                "stuck_percent": round(stuck_percent, 2),
                "longest_valid_days": round(longest_run / 288, 2)
            })
    extended = pd.DataFrame(rows, columns=["station_id", "longitude", "latitude", "capacity", "stuck_percent", "longest_valid_days"])
    extended.to_csv(output_path, index=False)
    print("Qualified extended", charger_type, "stations:", len(extended))
    return extended


# PatchTST is rebuilt exactly as in File 14 and only its saved WEIGHTS are loaded.
# Loading the whole .keras file would need to run the Lambda layers' stored Python code,
# which Keras blocks by default and which can break across Python versions.
def build_patchtst():
    patch_length = 3
    patch_stride = 3
    d_model = 32
    num_heads = 4
    ff_dim = 64
    transformer_blocks = 2
    dropout_rate = 0.1
    num_patches = 1 + (sequence_length - patch_length) // patch_stride
    inputs = Input(shape=(sequence_length, len(feature_columns)))
    patches = Lambda(lambda x: tf.signal.frame(x, frame_length=patch_length, frame_step=patch_stride, axis=1), output_shape=(num_patches, patch_length, len(feature_columns)))(inputs)
    patches = Permute((3, 1, 2))(patches)
    x = Dense(d_model)(patches)
    position_numbers = Lambda(lambda t: tf.tile(tf.range(num_patches)[None, :], [tf.shape(t)[0], 1]), output_shape=(num_patches,))(inputs)
    position_embedding = Embedding(input_dim=num_patches, output_dim=d_model)(position_numbers)
    position_embedding = Lambda(lambda t: tf.expand_dims(t, axis=1), output_shape=(1, num_patches, d_model))(position_embedding)
    x = x + position_embedding
    for block in range(transformer_blocks):
        attention_output = MultiHeadAttention(num_heads=num_heads, key_dim=d_model // num_heads, dropout=dropout_rate, attention_axes=(2,))(x, x)
        x = Add()([x, attention_output])
        x = LayerNormalization(epsilon=1e-6)(x)
        feed_forward = Dense(ff_dim, activation="relu")(x)
        feed_forward = Dropout(dropout_rate)(feed_forward)
        feed_forward = Dense(d_model)(feed_forward)
        x = Add()([x, feed_forward])
        x = LayerNormalization(epsilon=1e-6)(x)
    x = Flatten()(x)
    outputs = Dense(1, kernel_initializer="zeros")(x)
    return Model(inputs=inputs, outputs=outputs)


# Load everything one experiment needs ONCE: model, its training scaling, station pools
def load_resources(charger_type, horizon, use_extended):
    experiment = charger_type + "_" + str(horizon)
    model_name = model_choice[charger_type]
    model_path = Path("models") / model_name / (experiment + "_main.keras")
    scaling_path = results_folder / (model_name + "_" + experiment + "_scaling.csv")
    for path in [model_path, scaling_path]:
        if not path.exists():
            raise FileNotFoundError("Missing " + str(path) + " - this file is needed for " + experiment + " redirection")
    if model_name == "tcn":
        model = load_model(model_path)
    else:
        model = build_patchtst()
        model.load_weights(model_path)
    # Scaling from the model's own TRAINING data (never recalculated on February)
    scaling = pd.read_csv(scaling_path).set_index("feature").loc[feature_columns]
    count_column = charger_type + "_count"
    core = pd.read_csv(results_folder / ("final_" + charger_type + "_stations.csv"))
    pool = pd.DataFrame({"station_id": core["station_id"], "longitude": core["longitude"], "latitude": core["latitude"], "capacity": core[count_column], "pool": "core"})
    if use_extended:
        extended = get_extended_stations(charger_type, core["station_id"].tolist())
        extended = extended[["station_id", "longitude", "latitude", "capacity"]].copy()
        extended["pool"] = "extended"
        pool = pd.concat([pool, extended], ignore_index=True)
    return {
        "experiment": experiment,
        "charger_type": charger_type,
        "horizon": horizon,
        "model": model,
        "model_name": model_name,
        "means": scaling["mean"].to_numpy(dtype="float32"),
        "stds": scaling["std"].to_numpy(dtype="float32"),
        "pool": pool.set_index("station_id"),
        "timelines": {},
        "prediction_cache": {}
    }


def get_timeline(resources, station):
    if station not in resources["timelines"]:
        resources["timelines"][station] = load_timeline(station, resources["charger_type"])
    return resources["timelines"][station]


# Build the 12-step model input ending at grid position "end", using ONLY readings at or before "end".
# Returns None when any of the 12 readings is missing (no input is invented).
def build_sequence(resources, station, end):
    idle, busy = get_timeline(resources, station)
    start = end - sequence_length + 1
    if start < 0 or end >= grid_length:
        return None
    if np.isnan(idle[start:end + 1]).any() or np.isnan(busy[start:end + 1]).any():
        return None
    capacity = resources["pool"].loc[station, "capacity"]
    # Same clock time as the TARGET, one day / one week earlier (File 12: 1440 - horizon, 10080 - horizon)
    day_shift = (1440 - resources["horizon"]) // 5
    week_shift = (10080 - resources["horizon"]) // 5
    x = np.zeros((sequence_length, len(feature_columns)), dtype="float32")
    for row, j in enumerate(range(start, end + 1)):
        yesterday = idle[j - day_shift] if j - day_shift >= 0 else np.nan
        last_week = idle[j - week_shift] if j - week_shift >= 0 else np.nan
        x[row] = [idle[j], busy[j], capacity, grid_hour[j], grid_minute[j], grid_day_of_week[j], yesterday, last_week]
    x = (x - resources["means"]) / resources["stds"]
    # Missing yesterday / last week becomes 0 = training mean after scaling (same as Files 12 and 14)
    x[:, 6:8] = np.nan_to_num(x[:, 6:8], nan=0.0)
    return x


# Predict availability at end + horizon for several stations in ONE model call
# method "ml" = selected model, "persistence" = future equals current idle
def predict_stations(resources, stations, end, method):
    predictions = {}
    to_predict = []
    inputs = []
    for station in stations:
        key = (station, end, method)
        if key in resources["prediction_cache"]:
            predictions[station] = resources["prediction_cache"][key]
            continue
        x = build_sequence(resources, station, end)
        if x is None:
            predictions[station] = None
            continue
        current_idle = float(get_timeline(resources, station)[0][end])
        if method == "persistence":
            predictions[station] = current_idle
            resources["prediction_cache"][key] = current_idle
        else:
            to_predict.append(station)
            inputs.append(x)
    if len(inputs) > 0:
        change = resources["model"].predict(np.array(inputs), batch_size=batch_size, verbose=0).flatten()
        for station, predicted_change in zip(to_predict, change):
            current_idle = float(get_timeline(resources, station)[0][end])
            capacity = resources["pool"].loc[station, "capacity"]
            # Residual model: availability = current idle + predicted change, kept between 0 and capacity
            value = float(np.clip(current_idle + predicted_change, 0, capacity))
            predictions[station] = value
            resources["prediction_cache"][(station, end, method)] = value
    return predictions


# The recommendation itself. Never looks at readings after current_time.
def recommend(resources, station, current_time, method="ml"):
    result = {
        "station_id": station,
        "current_time": pd.Timestamp(current_time),
        "target_time": pd.Timestamp(current_time) + pd.Timedelta(minutes=resources["horizon"]),
        "method": method,
        "model_used": resources["model_name"] if method == "ml" else "persistence",
        "status": "",
        "current_idle": None,
        "predicted_idle": None,
        "redirection_required": None,
        "recommended_station_id": None,
        "recommended_predicted_idle": None,
        "recommended_pool": None,
        "distance_km": None,
        "top_alternatives": []
    }
    if station not in resources["pool"].index:
        result["status"] = "station is not a " + resources["charger_type"] + " station in the candidate list"
        return result
    end = grid_position(current_time)
    if end < 0 or end >= grid_length or grid_times[end] != pd.Timestamp(current_time):
        result["status"] = "time is outside the data or not on a 5-minute mark"
        return result
    original = predict_stations(resources, [station], end, method)[station]
    if original is None:
        result["status"] = "not enough valid readings in the last hour to make a prediction"
        return result
    result["current_idle"] = float(get_timeline(resources, station)[0][end])
    result["predicted_idle"] = original
    if original >= availability_threshold:
        result["redirection_required"] = False
        result["status"] = "keep original station"
        return result
    result["redirection_required"] = True
    # Same-type stations within the search radius (the original station is excluded)
    pool = resources["pool"]
    origin = pool.loc[station]
    nearby = []
    for candidate in pool.index:
        if candidate == station:
            continue
        d = distance_km(origin["latitude"], origin["longitude"], pool.loc[candidate, "latitude"], pool.loc[candidate, "longitude"])
        if d <= search_radius_km:
            nearby.append((candidate, d))
    if len(nearby) == 0:
        result["status"] = "no " + resources["charger_type"] + " station within " + str(search_radius_km) + " km"
        return result
    candidate_predictions = predict_stations(resources, [c for c, d in nearby], end, method)
    eligible = []
    for candidate, d in nearby:
        value = candidate_predictions[candidate]
        if value is not None and value >= availability_threshold:
            eligible.append((d, -value, candidate))
    if len(eligible) == 0:
        result["status"] = "nearby stations exist but none is predicted to have a free charger"
        return result
    # Nearest eligible station first; higher predicted availability breaks ties
    eligible.sort()
    d, negative_value, best = eligible[0]
    result["status"] = "redirect"
    result["recommended_station_id"] = best
    result["recommended_predicted_idle"] = -negative_value
    result["recommended_pool"] = pool.loc[best, "pool"]
    result["distance_km"] = d
    result["top_alternatives"] = [(c, round(dist, 2), round(-v, 2)) for dist, v, c in eligible[:3]]
    return result


def print_result(result, resources):
    print("\nSelected station:", result["station_id"])
    print("Charger type:", resources["charger_type"])
    print("Current time:", result["current_time"])
    print("Prediction horizon:", resources["horizon"], "minutes")
    print("Target time:", result["target_time"])
    print("Model used:", result["model_used"])
    if result["current_idle"] is None:
        print("\nNo recommendation:", result["status"])
        return
    print("\nCurrent available chargers:", round(result["current_idle"], 2))
    print("Predicted available chargers:", round(result["predicted_idle"], 2))
    print("Redirection required:", "Yes" if result["redirection_required"] else "No")
    if result["status"] == "redirect":
        print("\nRecommended alternative:")
        print("Station ID:", result["recommended_station_id"], "(" + result["recommended_pool"] + " station)")
        print("Distance:", round(result["distance_km"], 2), "km (straight-line)")
        print("Predicted available chargers:", round(result["recommended_predicted_idle"], 2))
        print("Top alternatives (station, km, predicted):", result["top_alternatives"])
    elif result["redirection_required"]:
        print("\nNo alternative:", result["status"])


# Runs only when this file is run directly, not when File 17 imports its functions
if __name__ == "__main__":
    resources = load_resources(charger_type, horizon, use_extended)
    result = recommend(resources, station_id, current_time, "ml")
    print_result(result, resources)
