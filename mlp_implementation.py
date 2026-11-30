
import tensorflow as tf
from tensorflow.keras import layers, models
import json
import time
from pathlib import Path

print("ELEPHANT MLP CLASSIFICATION STARTED", flush=True)

# Dataset paths
DATASET_ROOT = Path(r"C:\Users\Gayatri\Downloads\archive\dataset")
TRAIN_DIR = DATASET_ROOT / "train"
TEST_DIR = DATASET_ROOT / "test"

IMAGE_SIZE = (64, 64)
BATCH_SIZE = 16
SEED = 42

# Load training dataset
train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    validation_split=0.2,
    subset="training",
    seed=SEED,
    class_names=["African", "Asian"]
)

# Load validation dataset
val_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    class_names=["African", "Asian"]
)

# Load testing dataset
test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    class_names=["African", "Asian"]
)

print("Dataset loaded successfully!", flush=True)

# Build MLP model
model = models.Sequential([
    layers.Input(shape=(64, 64, 3)),
    layers.Rescaling(1.0 / 255),
    layers.Flatten(),

    layers.Dense(128, activation="relu"),
    layers.Dropout(0.3),

    layers.Dense(64, activation="relu"),
    layers.Dropout(0.2),

    layers.Dense(1, activation="sigmoid")
])

# Compile model
model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# Train model
print("\nMLP TRAINING STARTED", flush=True)
start_time = time.time()

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=10,
    verbose=1
)

# Evaluate model
print("\nEvaluating MLP model...", flush=True)

test_loss, test_accuracy = model.evaluate(test_ds)

# Save model
model.save("mlp_elephant_model.keras")

# Save history
with open("mlp_history.json", "w") as file:
    json.dump(
        {
            key: [float(value) for value in values]
            for key, values in history.history.items()
        },
        file,
        indent=4
    )

# Save results
results = {
    "test_accuracy": float(test_accuracy),
    "test_loss": float(test_loss),
    "training_time_seconds": round(time.time() - start_time, 2)
}

with open("mlp_results.json", "w") as file:
    json.dump(results, file, indent=4)

print("\n================================")
print("MLP TRAINING COMPLETED")
print("================================")
print("Test Accuracy:", round(test_accuracy * 100, 2), "%")
print("Test Loss:", round(test_loss, 4))
print("Training Time:", results["training_time_seconds"], "seconds")
print("Model saved successfully!")
