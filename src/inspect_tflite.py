import tensorflow as tf
import numpy as np
from preprocessing import preprocess_image

from pathlib import Path

MODEL_PATH = Path(
    "models/mobilenetv2_food11_fp32.tflite"
)

interpreter = tf.lite.Interpreter(
    model_path=str(MODEL_PATH),
    num_threads=1
)

interpreter.allocate_tensors()


input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

for name, details in [
    ("Input", input_details),
    ("Output", output_details)
]:

    print(f"\n--- {name} Tensor ---")

    for tensor in details:

        print("Name:", tensor["name"])
        print("Index:", tensor["index"])
        print("Shape:", tensor["shape"])
        print("Shape signature:", tensor["shape_signature"])
        print("Data type:", tensor["dtype"])
        print("Quantization:", tensor["quantization"])



SAMPLE_PATH = Path(
    "data/processed/food_11/training/Bread/107.jpg"
)

image = preprocess_image(SAMPLE_PATH)

input_tensor = np.expand_dims(image, axis=0)

print("\n--- Inference Input ---")

print("Shape:", input_tensor.shape)
print("Data type:", input_tensor.dtype)
print("Range:", input_tensor.min(), input_tensor.max())



interpreter.set_tensor(
    input_details[0]["index"],
    input_tensor
)

interpreter.invoke()

tflite_predictions = interpreter.get_tensor(
    output_details[0]["index"]
)

print("\n--- TFLite Predictions ---")

print("Output shape:", tflite_predictions.shape)
print("Probabilities:", tflite_predictions)
print("Sum:", tflite_predictions.sum())
print("Predicted class:", tflite_predictions.argmax(axis=1))
print("All values finite:", np.isfinite(tflite_predictions).all())


keras_model = tf.keras.models.load_model(
    "models/mobilenetv2_food11_fp32.keras",
    compile=False
)

keras_predictions = keras_model(
    input_tensor,
    training=False
).numpy()

print("\n--- Keras Predictions ---")

print("Probabilities:", keras_predictions)
print("Sum:", keras_predictions.sum())
print("Predicted class:", keras_predictions.argmax(axis=1))


difference = np.abs(
    keras_predictions - tflite_predictions
)

print("\n--- FP32 Conversion Equivalence ---")

print("Maximum absolute difference:", difference.max())
print("Mean absolute difference:", difference.mean())

print("Numerically equivalent:", np.allclose(
    keras_predictions,
    tflite_predictions,
    rtol=1e-4,
    atol=1e-5
))

print("Class predictions identical:", np.array_equal(
    keras_predictions.argmax(axis=1),
    tflite_predictions.argmax(axis=1)
))



