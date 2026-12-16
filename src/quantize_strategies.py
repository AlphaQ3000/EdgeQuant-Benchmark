import numpy as np
import pandas as pd
import tensorflow as tf
import time

from pathlib import Path
from preprocessing import preprocess_image

SAVED_MODEL_DIR = Path("models/saved_model_fp32")

CALIBRATION_DIR = Path("data/calibration")

MODEL_DIR = Path("models")

CALIBRATION_SIZE = 300

STRATEGIES = [
    "class_balanced",
    "quality_stratified"
]


def load_calibration_paths(strategy):

    manifest = (
        CALIBRATION_DIR / f"{strategy}_samples.csv"
    )

    samples = pd.read_csv(manifest)

    assert len(samples) == CALIBRATION_SIZE
    assert samples["image_path"].is_unique
    assert samples["split"].eq("training").all()

    paths = samples["image_path"].tolist()

    assert all(Path(path).is_file() for path in paths)

    return paths


def quantize_model(strategy):

    calibration_paths = load_calibration_paths(
        strategy
    )

    def representative_dataset():

        for path in calibration_paths:

            image = preprocess_image(path)

            assert image.shape == (224, 224, 3)
            assert image.dtype == np.float32
            assert np.isfinite(image).all()
            assert image.min() >= -1.0
            assert image.max() <= 1.0

            yield [np.expand_dims(image, axis=0)]

    converter = tf.lite.TFLiteConverter.from_saved_model(
        str(SAVED_MODEL_DIR)
    )

    converter.optimizations = [
        tf.lite.Optimize.DEFAULT
    ]

    converter.representative_dataset = (
        representative_dataset
    )

    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS_INT8
    ]

    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8

    print(f"\n--- {strategy.upper()} Conversion ---")

    print("Calibration images:",
          len(calibration_paths))

    start_time = time.perf_counter()

    tflite_model = converter.convert()

    elapsed = time.perf_counter() - start_time

    output = MODEL_DIR / (
        f"mobilenetv2_food11_int8_{strategy}.tflite"
    )

    output.write_bytes(tflite_model)

    print("Conversion time (seconds):",
          round(elapsed, 2))

    print("Model size (bytes):",
          output.stat().st_size)

    print("Model size (MiB):",
          round(output.stat().st_size / (1024 ** 2), 4))

    print("Model saved to:", output)

    return output



def verify_model(model_path):

    interpreter = tf.lite.Interpreter(
        model_path=str(model_path),
        num_threads=1,
        experimental_op_resolver_type=(
            tf.lite.experimental.OpResolverType
            .BUILTIN_WITHOUT_DEFAULT_DELEGATES
        )
    )

    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]

    assert input_details["dtype"] == np.int8
    assert output_details["dtype"] == np.int8

    assert tuple(input_details["shape"]) == (
        1, 224, 224, 3
    )

    assert tuple(output_details["shape"]) == (1, 11)

    input_scale, input_zero_point = (
        input_details["quantization"]
    )

    output_scale, output_zero_point = (
        output_details["quantization"]
    )

    assert input_scale > 0
    assert output_scale > 0

    floating_tensors = [
        tensor["name"]
        for tensor in interpreter.get_tensor_details()
        if np.issubdtype(tensor["dtype"], np.floating)
    ]

    assert len(floating_tensors) == 0

    print("\n--- Model Verification ---")

    print("Input quantization:",
          input_details["quantization"])

    print("Output quantization:",
          output_details["quantization"])

    print("Representable input minimum:",
          input_scale * (-128 - input_zero_point))

    print("Representable input maximum:",
          input_scale * (127 - input_zero_point))

    print("Floating-point tensors:",
          len(floating_tensors))

    print("All structural verification checks passed.")



def main():

    random_paths = load_calibration_paths("random")

    diagnostic_paths = pd.read_csv(
        CALIBRATION_DIR / "diagnostic_samples.csv"
    )["image_path"].tolist()

    assert random_paths == diagnostic_paths

    random_model = MODEL_DIR / (
        "mobilenetv2_food11_int8_corrected.tflite"
    )

    assert random_model.is_file()

    print("\n--- Existing Random INT8 Model ---")

    verify_model(random_model)

    for strategy in STRATEGIES:

        model_path = quantize_model(strategy)

        verify_model(model_path)

    print("\nAll calibration models are ready.")


if __name__ == "__main__":

    main()


