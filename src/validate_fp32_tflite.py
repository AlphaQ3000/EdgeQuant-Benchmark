import numpy as np
import tensorflow as tf
import time

from pathlib import Path
from preprocessing import preprocess_image
from dataset_pipeline import df

MODEL_PATH = Path(
    "models/mobilenetv2_food11_fp32.tflite"
)

NUM_THREADS = 1

interpreter = tf.lite.Interpreter(
    model_path=str(MODEL_PATH),
    num_threads=NUM_THREADS
)

interpreter.allocate_tensors()

input_index = interpreter.get_input_details()[0]["index"]
output_index = interpreter.get_output_details()[0]["index"]

validation_df = df[df["split"] == "validation"]

paths = validation_df["image_path"].to_numpy(dtype=str)

labels = validation_df["label"].to_numpy(dtype=np.int32)



with np.load(
    "data/features/validation_features.npz",
    allow_pickle=False
) as data:

    cached_features = data["features"]
    cached_labels = data["labels"]
    cached_paths = data["image_paths"]

assert np.array_equal(paths, cached_paths)
assert np.array_equal(labels, cached_labels)

classifier = tf.keras.models.load_model(
    "models/food11_classifier_head.keras",
    compile=False
)

reference_predictions = classifier.predict(
    cached_features,
    batch_size=16,
    verbose=0
)



all_predictions = np.empty(
    (len(paths), 11),
    dtype=np.float32
)

start_time = time.perf_counter()

print("\n--- FP32 TFLite Validation ---")

for index, path in enumerate(paths):

    image = preprocess_image(path)

    input_tensor = np.expand_dims(image, axis=0)

    interpreter.set_tensor(
        input_index,
        input_tensor
    )

    interpreter.invoke()

    prediction = interpreter.get_tensor(output_index)

    all_predictions[index] = prediction[0]

    if (index + 1) % 500 == 0:

        print(f"Processed: {index + 1}/{len(paths)}")

elapsed = time.perf_counter() - start_time

assert np.isfinite(all_predictions).all()

np.testing.assert_allclose(
    all_predictions.sum(axis=1),
    1.0,
    rtol=0,
    atol=1e-5
)



predicted_classes = all_predictions.argmax(axis=1)

reference_classes = reference_predictions.argmax(axis=1)

accuracy = np.mean(predicted_classes == labels)

reference_accuracy = np.mean(reference_classes == labels)

agreement = np.mean(
    predicted_classes == reference_classes
)

difference = np.abs(
    all_predictions - reference_predictions
)

loss_function = tf.keras.losses.SparseCategoricalCrossentropy()

validation_loss = float(
    loss_function(labels, all_predictions).numpy()
)

print("\n--- FP32 TFLite Validation Summary ---")

print("Images evaluated:", len(labels))

print("Validation accuracy:", accuracy)

print("Validation loss:", validation_loss)

print("Reference accuracy:", reference_accuracy)

print("Accuracy difference:", accuracy - reference_accuracy)

print("Class prediction agreement:", agreement)

print("Class prediction mismatches:",
      np.sum(predicted_classes != reference_classes))

print("Maximum absolute difference:", difference.max())

print("Mean absolute difference:", difference.mean())

print("Total validation time (seconds):", round(elapsed, 2))



