import tensorflow as tf
from pathlib import Path
import time

MODEL_PATH = Path(
    "models/mobilenetv2_food11_fp32.keras"
)

EXPORT_DIR = Path(
    "models/saved_model_fp32"
)

TFLITE_PATH = Path(
    "models/mobilenetv2_food11_fp32.tflite"
)



model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

print("Model:", model.name)
print("Input shape:", model.input_shape)
print("Output shape:", model.output_shape)

assert model.count_params() == 2272075

model.export(str(EXPORT_DIR))

print("SavedModel exported to:", EXPORT_DIR)



converter = tf.lite.TFLiteConverter.from_saved_model(
    str(EXPORT_DIR)
)

converter.optimizations = []

start_time = time.perf_counter()

tflite_model = converter.convert()

elapsed = time.perf_counter() - start_time

TFLITE_PATH.write_bytes(tflite_model)

print("\n--- FP32 TFLite Conversion ---")

print("Conversion time (seconds):", round(elapsed, 2))

print("Model size (bytes):", TFLITE_PATH.stat().st_size)

print("Model size (MiB):",
      round(TFLITE_PATH.stat().st_size / (1024 ** 2), 4))

print("Model saved to:", TFLITE_PATH)



