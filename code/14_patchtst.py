import numpy as np
import pandas as pd
import tensorflow as tf
from pathlib import Path

from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input,
    Lambda,
    Permute,
    Dense,
    Embedding,
    MultiHeadAttention,
    LayerNormalization,
    Dropout,
    Add,
    Flatten
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping

from sklearn.metrics import mean_absolute_error, mean_squared_error

# Change this variable to run different experiments
experiment = "slow_60"  # fast_30, fast_60, slow_30, slow_60

# Keep False if no testing is required
run_test = True

charger_type, horizon = experiment.split("_")
horizon = int(horizon)

sequence_length = 12

# 3 readings = 15-minute patch
# 12 readings become 4 patches
patch_length = 3
patch_stride = 3

d_model = 32
num_heads = 4
ff_dim = 64
transformer_blocks = 2
dropout_rate = 0.1

epochs = 20
batch_size = 512
learning_rate = 0.001

num_patches = ( 1 + (sequence_length - patch_length) // patch_stride )
np.random.seed(42)
tf.random.set_seed(42)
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
needed_columns = [
    "station_id",
    "time",
    "current_idle",
    "current_busy",
    "capacity",
    "hour",
    "minute",
    "day_of_week",
    "target"
]

past_features = [ (1440 - horizon, "idle_same_time_yesterday"), (10080 - horizon, "idle_same_time_last_week") ]
folder = "data/processed/model_data/" + charger_type + "/"
results_folder = Path("outputs/results")
models_folder = Path("models/patchtst")
results_folder.mkdir(parents=True,exist_ok=True)
models_folder.mkdir(parents=True,exist_ok=True)
# Add yesterday / last week values
def add_past_values(data, history):
    for minutes, column in past_features:
        past = history.copy()
        past["time"] = (past["time"]+ pd.Timedelta(minutes=minutes))
        past = past.rename(columns={"current_idle": column})
        data = data.merge(past,on=["station_id","time"],how="left")
    return data

# Scale features with TRAINING mean and std
def scale_features(data):
    for column in feature_columns:
        data[column] = (data[column] - feature_means[column]) / feature_stds[column]
    # Missing historical context becomes the training mean
    # After scaling, training mean = 0
    data["idle_same_time_yesterday"] = ( data["idle_same_time_yesterday"] .fillna(0) )
    data["idle_same_time_last_week"] = ( data["idle_same_time_last_week"] .fillna(0) )
    return data
# Uses every Fast training sequence
# Uses every third Slow sequence to reduce memory
if charger_type == "fast":
    train_step = 1
else:
    train_step = 3
# Creates temporal sequences
def create_sequences(data, step):
    data = data.sort_values( ["station_id","time"] )
    data = data.reset_index(drop=True)
    if data[feature_columns].isnull().values.any():
        raise ValueError("Missing feature values found")
    station_ids = data["station_id"].unique()
    end_positions = {}
    total = 0
    # First find every valid sequence ending position
    for station_id in station_ids:
        station = data[ data["station_id"] == station_id ]
        times = station["time"].to_numpy()
        ends = np.arange( sequence_length - 1, len(station) )
        starts = ( ends - sequence_length + 1 )
        # 12 readings must cover exactly 55 minutes
        # Example: 10:00, 10:05, ..., 10:55
        valid = ( (times[ends] - times[starts]) == np.timedelta64(55,"m") )
        ends = ends[valid]
        # Different Slow stations start at different positions
        offset = int(station_id) % step
        ends = ends[offset::step]
        end_positions[station_id] = ends
        total = total + len(ends)
    # Allocate arrays once
    X = np.zeros( ( total, sequence_length, len(feature_columns) ), dtype="float32" )
    y = np.zeros( total, dtype="float32" )
    current_values = np.zeros( total, dtype="float32" )
    row = 0
    for station_id in station_ids:
        station = data[ data["station_id"] == station_id ]
        features = station[ feature_columns ].to_numpy(dtype="float32")
        current_idle = ( station["current_idle_raw"] .to_numpy(dtype="float32") )
        target_change = ( station["target"] - station["current_idle_raw"] ).to_numpy(dtype="float32")
        for i in end_positions[station_id]:
            X[row] = features[ i - sequence_length + 1: i + 1 ]
            y[row] = target_change[i]
            current_values[row] = ( current_idle[i] )
            row = row + 1
    return X,y,current_values

print("\nExperiment:")
print(experiment)

# Load training and validation data
train = pd.read_csv( folder + "train_" + str(horizon) + ".csv", usecols=needed_columns )

validation = pd.read_csv( folder + "validation_" + str(horizon) + ".csv", usecols=needed_columns )

train["time"] = pd.to_datetime( train["time"] )

validation["time"] = pd.to_datetime( validation["time"] )

# Past values from training + validation
# Only earlier observations are looked up
history = pd.concat([
    train[[ "station_id", "time", "current_idle" ]],
    validation[[ "station_id", "time", "current_idle" ]]
])

train = add_past_values( train, history )

validation = add_past_values( validation, history )

# Keep late January history for February later
january_history = validation.loc[ validation["time"] >= "2023-01-24", [ "station_id", "time", "current_idle" ] ].copy()

del history

# Keep unscaled current availability
train["current_idle_raw"] = ( train["current_idle"] )

validation["current_idle_raw"] = ( validation["current_idle"] )

print("\nTraining rows:")
print(len(train))

print("\nValidation rows:")
print(len(validation))

# Calculate scaling using TRAINING data only
feature_means = ( train[feature_columns].mean() )

feature_stds = ( train[feature_columns].std() )

# Prevent division by zero
for column in feature_columns:

    if feature_stds[column] == 0:
        feature_stds[column] = 1

train = scale_features(train)

validation = scale_features(validation)

# Save scaling values
scaling_results = pd.DataFrame({ "feature": feature_columns, "mean": feature_means.values, "std": feature_stds.values })

scaling_results.to_csv( results_folder / ("patchtst_" + experiment + "_scaling.csv"), index=False )

print("\nCreating training sequences...")

X_train,y_train,current_train = ( create_sequences( train, train_step ) )

print("Creating validation sequences...")

X_validation,y_validation,current_validation = ( create_sequences( validation, 1 ) )

del train, validation

print("\nTraining sequences:")
print(len(X_train))

print("\nValidation sequences:")
print(len(X_validation))

print("\nSequence shape:")
print(X_train.shape)

print("\nNumber of patches:")
print(num_patches)

# PatchTST input
inputs = Input( shape=( sequence_length, len(feature_columns) ) )

# Break each feature's time series into patches
#
# Before:
# (batch, 12 time steps, 8 features)
#
# After framing:
# (batch, 4 patches, 3 readings, 8 features)
patches = Lambda(
    lambda x: tf.signal.frame( x, frame_length=patch_length, frame_step=patch_stride, axis=1 ),
    output_shape=( num_patches, patch_length, len(feature_columns) )
)(inputs)

# Move feature/channel dimension first
#
# Shape:
# (batch, 8 features, 4 patches, 3 readings)
patches = Permute( (3,1,2) )(patches)

# Convert each 3-reading patch into a learned vector
#
# Shape:
# (batch, 8 features, 4 patches, d_model)
x = Dense( d_model )(patches)

# Create patch position numbers
position_numbers = Lambda(
    lambda t: tf.tile( tf.range(num_patches)[None,:], [tf.shape(t)[0],1] ),
    output_shape=(num_patches,)
)(inputs)

# Learn one position vector for every patch
position_embedding = Embedding( input_dim=num_patches, output_dim=d_model )(position_numbers)

# Add feature dimension so the same positions
# are used for every feature channel
position_embedding = Lambda(
    lambda t: tf.expand_dims( t, axis=1 ),
    output_shape=( 1, num_patches, d_model )
)(position_embedding)

x = x + position_embedding

# Transformer encoder blocks
for block in range(transformer_blocks):

    # Self-attention over the PATCH dimension
    # Each feature/channel is processed independently
    attention_output = MultiHeadAttention(
        num_heads=num_heads,
        key_dim=d_model // num_heads,
        dropout=dropout_rate,
        attention_axes=(2,)
    )(
        x,
        x
    )
    x = Add()([ x, attention_output ])
    x = LayerNormalization( epsilon=1e-6 )(x)
    # Feed-forward part of Transformer
    feed_forward = Dense( ff_dim, activation="relu" )(x)
    feed_forward = Dropout( dropout_rate )(feed_forward)
    feed_forward = Dense( d_model )(feed_forward)
    x = Add()([ x, feed_forward ])
    x = LayerNormalization( epsilon=1e-6 )(x)

# Combine encoded patches
x = Flatten()(x)

# Predict change in available chargers
# Start from 0 change = persistence
outputs = Dense( 1, kernel_initializer="zeros" )(x)

model = Model( inputs=inputs, outputs=outputs )

# Compile PatchTST
model.compile( optimizer=Adam( learning_rate=learning_rate ), loss="mae" )

print("\nPatchTST model:")
model.summary()

early_stopping = EarlyStopping( monitor="val_loss", patience=3, restore_best_weights=True )

# Train model
history = model.fit(
    X_train,
    y_train,
    validation_data=( X_validation, y_validation ),
    epochs=epochs,
    batch_size=batch_size,
    callbacks=[early_stopping]
)

# Predict validation data
validation_change = model.predict( X_validation, batch_size=batch_size ).flatten()

# Convert predicted change back to availability
validation_prediction = ( validation_change + current_validation )

validation_actual = ( y_validation + current_validation )

# PatchTST validation errors
validation_mae = mean_absolute_error( validation_actual, validation_prediction )

validation_rmse = mean_squared_error( validation_actual, validation_prediction ) ** 0.5

# Persistence baseline on exactly same rows
persistence_mae = mean_absolute_error( validation_actual, current_validation )

persistence_rmse = mean_squared_error( validation_actual, current_validation ) ** 0.5

print("\nValidation Results:", experiment)

print("PatchTST MAE:")
print(round(validation_mae,4))

print("PatchTST RMSE:")
print(round(validation_rmse,4))

print("\nPersistence Baseline:")

print("MAE:")
print(round(persistence_mae,4))

print("RMSE:")
print(round(persistence_rmse,4))

# Save validation results
validation_results = pd.DataFrame([{
    "experiment": experiment,
    "training_sequences":
        len(X_train),
    "validation_sequences":
        len(X_validation),
    "sequence_length":
        sequence_length,
    "patch_length":
        patch_length,
    "patch_stride":
        patch_stride,
    "number_of_patches":
        num_patches,
    "validation_mae":
        round(validation_mae,4),
    "validation_rmse":
        round(validation_rmse,4),
    "persistence_mae":
        round(persistence_mae,4),
    "persistence_rmse":
        round(persistence_rmse,4),
    "epochs_trained":
        len(history.history["loss"])
}])

validation_results.to_csv( results_folder / ( "patchtst_" + experiment + "_validation.csv" ), index=False )

# Save PatchTST model
model.save( models_folder / ( experiment + "_main.keras" ) )

print( "\nValidation results and model saved successfully!" )

# February testing
if run_test:

    # Free training arrays before loading test
    del X_train
    del y_train
    del current_train
    test = pd.read_csv( folder + "test_" + str(horizon) + ".csv", usecols=needed_columns )
    test["time"] = pd.to_datetime( test["time"] )
    # February historical values can use
    # late January and earlier February observations
    history = pd.concat([ january_history, test[[ "station_id", "time", "current_idle" ]] ])
    test = add_past_values( test, history )
    test["current_idle_raw"] = ( test["current_idle"] )
    print("\nFebruary test rows:")
    print(len(test))
    # Use TRAINING scaling only
    test = scale_features(test)
    print("\nCreating test sequences...")
    X_test,y_test,current_test = ( create_sequences( test, 1 ) )
    print("\nTest sequences:")
    print(len(X_test))
    # Predict February data
    test_change = model.predict( X_test, batch_size=batch_size ).flatten()
    test_prediction = ( test_change + current_test )
    test_actual = ( y_test + current_test )
    # PatchTST test errors
    test_mae = mean_absolute_error( test_actual, test_prediction )
    test_rmse = mean_squared_error( test_actual, test_prediction ) ** 0.5
    # Persistence on same test rows
    persistence_test_mae = ( mean_absolute_error( test_actual, current_test ) )
    persistence_test_rmse = ( mean_squared_error( test_actual, current_test ) ** 0.5 )
    print( "\nFebruary Test Results:", experiment )
    print("PatchTST MAE:")
    print(round(test_mae,4))
    print("PatchTST RMSE:")
    print(round(test_rmse,4))
    print("\nPersistence Baseline:")
    print("MAE:")
    print(round(persistence_test_mae,4))
    print("RMSE:")
    print(round(persistence_test_rmse,4))
    # Save February results
    test_results = pd.DataFrame([{
        "experiment":
            experiment,
        "test_sequences":
            len(X_test),
        "test_mae":
            round(test_mae,4),
        "test_rmse":
            round(test_rmse,4),
        "persistence_mae":
            round(persistence_test_mae,4),
        "persistence_rmse":
            round(persistence_test_rmse,4)
    }])
    test_results.to_csv(results_folder/ ("patchtst_"+ experiment+ "_test.csv"),index=False)
    print("\nTest results saved successfully!")
