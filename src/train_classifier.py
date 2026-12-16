import numpy as np
import tensorflow as tf
import time

from pathlib import Path
from dataset_pipeline import NUM_CLASSES

FEATURE_DIR = Path("data/features")

SEED = 42
BATCH_SIZE = 16
EPOCHS = 20
FEATURE_DIM = 1280

tf.keras.utils.set_random_seed(SEED)


def load_features(split):

    path = FEATURE_DIR / f"{split}_features.npz"

    with np.load(path, allow_pickle=False) as data:

        features = data["features"]
        labels = data["labels"]

    assert features.shape == (len(labels), FEATURE_DIM)
    assert features.dtype == np.float32
    assert np.isfinite(features).all()
    assert labels.min() >= 0
    assert labels.max() < NUM_CLASSES

    return features, labels


X_train, y_train = load_features("training")
X_val, y_val = load_features("validation")

print("Training features:", X_train.shape)
print("Training labels:", y_train.shape)

print("Validation features:", X_val.shape)
print("Validation labels:", y_val.shape)



inputs = tf.keras.Input(
    shape=(FEATURE_DIM,),
    dtype=tf.float32,
    name="cached_features"
)

outputs = tf.keras.layers.Dense(
    NUM_CLASSES,
    activation="softmax",
    name="food_classifier"
)(inputs)

classifier = tf.keras.Model(
    inputs=inputs,
    outputs=outputs,
    name="food11_classifier_head"
)

classifier.summary()

assert classifier.count_params() == 14091



classifier.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(
        from_logits=False
    ),
    metrics=[
        tf.keras.metrics.SparseCategoricalAccuracy(
            name="accuracy"
        )
    ]
)



early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    mode="min",
    patience=3,
    restore_best_weights=True,
    verbose=1
)




start_time = time.perf_counter()

history = classifier.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    shuffle=True,
    callbacks=[early_stopping],
    verbose=2
)

elapsed = time.perf_counter() - start_time

print("\n--- Training Summary ---")

print("Epochs completed:", len(history.history["loss"]))

print("Best validation loss:",
      min(history.history["val_loss"]))

print("Best observed validation accuracy:",
      max(history.history["val_accuracy"]))

print("Training time (seconds):", round(elapsed, 2))



val_loss, val_accuracy = classifier.evaluate(
    X_val,
    y_val,
    batch_size=BATCH_SIZE,
    verbose=0
)

print("\n--- Restored Classifier Performance ---")

print("Validation loss:", val_loss)
print("Validation accuracy:", val_accuracy)

MODEL_DIR = Path("models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT = MODEL_DIR / "food11_classifier_head.keras"

classifier.save(OUTPUT)

print("Classifier saved to:", OUTPUT)



