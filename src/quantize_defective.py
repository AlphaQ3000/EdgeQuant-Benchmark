import numpy as np
import pandas as pd
import tensorflow as tf
import time

from pathlib import Path
from preprocessing import load_image

SAVED_MODEL_DIR = Path("models/saved_model_fp32")

CALIBRATION_MANIFEST = Path(
    "data/calibration/diagnostic_samples.csv"
)

OUTPUT = Path(
    "models/mobilenetv2_food11_int8_defective.tflite"
)

calibration_df = pd.read_csv(CALIBRATION_MANIFEST)

calibration_paths = calibration_df["image_path"].tolist()

assert len(calibration_paths) == 300
assert len(set(calibration_paths)) == 300
assert calibration_df["split"].eq("training").all()


def calibration_preprocess(file_path):

    pixels = load_image(file_path)

    pixels = pixels.astype(np.float32)

    normalized = pixels / 255.0

    return normalized


def representative_dataset():

    for path in calibration_paths:

        image = calibration_preprocess(path)

        input_tensor = np.expand_dims(image, axis=0)

        yield [input_tensor]




converter = tf.lite.TFLiteConverter.from_saved_model(
    str(SAVED_MODEL_DIR)
)

converter.optimizations = [
    tf.lite.Optimize.DEFAULT
]

converter.representative_dataset = representative_dataset

converter.target_spec.supported_ops = [
    tf.lite.OpsSet.TFLITE_BUILTINS_INT8
]

converter.inference_input_type = tf.int8

converter.inference_output_type = tf.int8



print("\n--- Defective INT8 Conversion ---")

print("Calibration images:", len(calibration_paths))

start_time = time.perf_counter()

tflite_model = converter.convert()

elapsed = time.perf_counter() - start_time

OUTPUT.write_bytes(tflite_model)

print("Conversion time (seconds):", round(elapsed, 2))

print("Model size (bytes):", OUTPUT.stat().st_size)

print("Model size (MiB):",
      round(OUTPUT.stat().st_size / (1024 ** 2), 4))

print("Model saved to:", OUTPUT)



