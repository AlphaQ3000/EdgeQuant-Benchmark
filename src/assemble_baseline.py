import numpy as np
import tensorflow as tf

from pathlib import Path
from dataset_pipeline import create_dataset, df

BACKBONE_PATH = Path("mobilenet_v2_fp32.keras")

CLASSIFIER_PATH = Path(
    "models/food11_classifier_head.keras"
)


original_model = tf.keras.models.load_model(
    BACKBONE_PATH,
    compile=False
)

classifier = tf.keras.models.load_model(
    CLASSIFIER_PATH,
    compile=False
)

backbone = tf.keras.Model(
    inputs=original_model.input,
    outputs=original_model.layers[-2].output,
    name="mobilenetv2_backbone"
)

backbone.trainable = False

print("Backbone output:", backbone.output_shape)
print("Classifier input:", classifier.input_shape)
print("Classifier output:", classifier.output_shape)


inputs = tf.keras.Input(
    shape=(224, 224, 3),
    dtype=tf.float32,
    name="food_image"
)

features = backbone(inputs, training=False)

trained_head = classifier.get_layer("food_classifier")

outputs = trained_head(features)

model = tf.keras.Model(
    inputs=inputs,
    outputs=outputs,
    name="mobilenetv2_food11_fp32"
)

model.summary()

assert model.count_params() == 2272075



validation_dataset = create_dataset("validation")

images, labels = next(iter(validation_dataset))

batch_size = len(images)

with np.load(
    "data/features/validation_features.npz",
    allow_pickle=False
) as data:

    cached_features = data["features"][:batch_size]
    cached_labels = data["labels"][:batch_size]
    cached_paths = data["image_paths"][:batch_size]

expected_paths = df.loc[
    df["split"] == "validation",
    "image_path"
].to_numpy(dtype=str)[:batch_size]

assert np.array_equal(cached_paths, expected_paths)
assert np.array_equal(labels.numpy(), cached_labels)



fresh_features = backbone(
    images,
    training=False
).numpy()

feature_difference = np.abs(
    fresh_features - cached_features
)

print("\n--- Feature Equivalence ---")

print("Maximum difference:", feature_difference.max())

print("Mean difference:", feature_difference.mean())

np.testing.assert_allclose(
    fresh_features,
    cached_features,
    rtol=1e-5,
    atol=1e-5
)


cached_predictions = classifier(
    cached_features,
    training=False
).numpy()

end_to_end_predictions = model(
    images,
    training=False
).numpy()

difference = np.abs(
    cached_predictions - end_to_end_predictions
)

print("\n--- Prediction Equivalence ---")

print("Output shape:", end_to_end_predictions.shape)
print("Maximum difference:", difference.max())
print("Mean difference:", difference.mean())

print("Numerically equivalent:", np.allclose(
    cached_predictions,
    end_to_end_predictions,
    rtol=1e-5,
    atol=1e-6
))

print("Class predictions identical:", np.array_equal(
    cached_predictions.argmax(axis=1),
    end_to_end_predictions.argmax(axis=1)
))



accuracy_metric = tf.keras.metrics.SparseCategoricalAccuracy()

loss_metric = tf.keras.metrics.Mean()

loss_function = tf.keras.losses.SparseCategoricalCrossentropy(
    from_logits=False,
    reduction="none"
)

processed = 0

print("\n--- Full FP32 Validation ---")



for images, labels in validation_dataset:

    predictions = model(images, training=False)

    losses = loss_function(labels, predictions)

    accuracy_metric.update_state(labels, predictions)

    loss_metric.update_state(losses)

    processed += len(images)

print("Images evaluated:", processed)

validation_accuracy = float(accuracy_metric.result().numpy())
validation_loss = float(loss_metric.result().numpy())

print("Validation accuracy:", validation_accuracy)
print("Validation loss:", validation_loss)

assert processed == 3111



REFERENCE_ACCURACY = 0.8299582004547119
REFERENCE_LOSS = 0.5246478319168091

accuracy_difference = abs(
    validation_accuracy - REFERENCE_ACCURACY
)

loss_difference = abs(
    validation_loss - REFERENCE_LOSS
)

print("\n--- Baseline Performance Equivalence ---")

print("Accuracy difference:", accuracy_difference)
print("Loss difference:", loss_difference)

assert accuracy_difference <= 1e-6
assert loss_difference <= 1e-5

print("Baseline performance verification passed.")



MODEL_DIR = Path("models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT = MODEL_DIR / "mobilenetv2_food11_fp32.keras"

model.save(OUTPUT)

print("\n--- FP32 Baseline Saved ---")
print("Model path:", OUTPUT)

print("File size (MiB):",
      round(OUTPUT.stat().st_size / (1024 ** 2), 4))



