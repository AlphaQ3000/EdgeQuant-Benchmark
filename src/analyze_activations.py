import numpy as np
import pandas as pd
import tensorflow as tf
import time

from pathlib import Path
from preprocessing import load_image

MODEL_PATH = Path(
    "models/mobilenetv2_food11_fp32.keras"
)

INT8_MODEL_PATH = Path(
    "models/mobilenetv2_food11_int8_defective.tflite"
)

MANIFEST = Path(
    "data/calibration/diagnostic_samples.csv"
)

calibration_df = pd.read_csv(MANIFEST)

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

backbone = model.get_layer(
    "mobilenetv2_backbone"
)


LAYER_NAMES = [
    "Conv1",
    "Conv1_relu",
    "block_6_expand_relu",
    "out_relu",
    "global_average_pooling2d"
]

print("\n--- Selected Inspection Layers ---")

for name in LAYER_NAMES:

    layer = backbone.get_layer(name)

    print(
        name,
        type(layer).__name__,
        layer.output.shape
    )




inspection_model = tf.keras.Model(
    inputs=backbone.input,
    outputs=[
        backbone.get_layer(name).output
        for name in LAYER_NAMES
    ],
    name="activation_inspection_model"
)

print("\nInspection model input:",
      inspection_model.input_shape)

print("Number of inspection outputs:",
      len(inspection_model.outputs))

print("Inspection output shapes:",
      inspection_model.output_shape)




interpreter = tf.lite.Interpreter(
    model_path=str(INT8_MODEL_PATH),
    num_threads=1
)

interpreter.allocate_tensors()

input_details = interpreter.get_input_details()[0]

scale, zero_point = input_details["quantization"]

assert input_details["dtype"] == np.int8
assert scale > 0

print("\nInput scale:", scale)
print("Input zero point:", zero_point)



def create_input_conditions(file_path):

    pixels = load_image(file_path).astype(np.float32)

    correct = pixels / 127.5 - 1.0

    defective = pixels / 255.0

    raw_quantized = np.rint(
        correct.astype(np.float64) / scale
    ) + zero_point

    quantized = np.clip(
        raw_quantized, -128, 127
    ).astype(np.int8)

    reconstructed = (
        scale * (
            quantized.astype(np.float64) - zero_point
        )
    ).astype(np.float32)

    return {
        "correct": np.expand_dims(correct, axis=0),
        "defective": np.expand_dims(defective, axis=0),
        "reconstructed": np.expand_dims(
            reconstructed, axis=0
        )
    }



sample_path = calibration_df.iloc[0]["image_path"]

conditions = create_input_conditions(sample_path)

print("\n--- Input Condition Verification ---")

for name, tensor in conditions.items():

    assert tensor.shape == (1, 224, 224, 3)
    assert tensor.dtype == np.float32
    assert np.isfinite(tensor).all()

    print(
        name,
        "Shape:", tensor.shape,
        "Min:", tensor.min(),
        "Max:", tensor.max(),
        "Mean:", tensor.mean()
    )



activations = inspection_model(
    conditions["correct"],
    training=False
)

print("\n--- Activation Extraction Verification ---")

for name, activation in zip(
    LAYER_NAMES, activations
):

    values = activation.numpy()

    assert np.isfinite(values).all()

    print(
        name,
        "Shape:", values.shape,
        "Min:", round(float(values.min()), 6),
        "Max:", round(float(values.max()), 6),
        "Mean:", round(float(values.mean()), 6)
    )



def activation_statistics(values):

    assert np.isfinite(values).all()

    return {
        "minimum": float(values.min()),
        "maximum": float(values.max()),
        "mean": float(values.mean(dtype=np.float64)),
        "std": float(values.std(dtype=np.float64)),
        "zero_pct": float(np.mean(values == 0) * 100),
        "six_pct": float(np.mean(values == 6) * 100)
    }



def activation_error(reference, alternative):

    assert reference.shape == alternative.shape

    difference = (
        alternative.astype(np.float64)
        - reference.astype(np.float64)
    )

    mae = np.mean(np.abs(difference))

    rmse = np.sqrt(
        np.mean(np.square(difference))
    )

    reference_rms = np.sqrt(
        np.mean(
            np.square(reference.astype(np.float64))
        )
    )

    normalized_rmse = (
        rmse / reference_rms
        if reference_rms > 0
        else np.nan
    )

    return {
        "mae": float(mae),
        "rmse": float(rmse),
        "normalized_rmse": float(normalized_rmse)
    }



statistics_records = []
error_records = []

start_time = time.perf_counter()

total_images = len(calibration_df)

print("\n--- Comparative Activation Analysis ---")

for index, record in enumerate(
    calibration_df.to_dict("records"), start=1
):

    conditions = create_input_conditions(
        record["image_path"]
    )

    reference_outputs = [
        tensor.numpy()
        for tensor in inspection_model(
            conditions["correct"],
            training=False
        )
    ]

    for condition_name, input_tensor in conditions.items():

        if condition_name == "correct":

            outputs = reference_outputs

        else:

            outputs = [
                tensor.numpy()
                for tensor in inspection_model(
                    input_tensor,
                    training=False
                )
            ]

        for layer_index, layer_name in enumerate(
            LAYER_NAMES
        ):

            values = outputs[layer_index]

            statistics_records.append({
                "image_path": record["image_path"],
                "quality_stratum": record["quality_stratum"],
                "layer": layer_name,
                "condition": condition_name,
                **activation_statistics(values)
            })

            if condition_name != "correct":

                errors = activation_error(
                    reference_outputs[layer_index],
                    values
                )

                error_records.append({
                    "image_path": record["image_path"],
                    "quality_stratum": record["quality_stratum"],
                    "layer": layer_name,
                    "condition": condition_name,
                    **errors
                })

        del outputs

    del reference_outputs

    if index % 25 == 0 or index == total_images:

        print(
            f"Processed {index}/{total_images} images",
            flush=True
        )




statistics_df = pd.DataFrame(statistics_records)

errors_df = pd.DataFrame(error_records)

assert len(statistics_df) == 4500
assert len(errors_df) == 3000

statistics_summary = statistics_df.groupby(
    ["layer", "condition"]
).agg(
    minimum=("minimum", "min"),
    maximum=("maximum", "max"),
    mean_activation=("mean", "mean"),
    mean_image_std=("std", "mean"),
    mean_zero_pct=("zero_pct", "mean"),
    mean_six_pct=("six_pct", "mean")
).reindex(
    pd.MultiIndex.from_product([
        LAYER_NAMES,
        ["correct", "defective", "reconstructed"]
    ], names=["layer", "condition"])
)

print("\n--- Activation Distribution Summary ---")

print(statistics_summary.round(6).to_string())

error_summary = errors_df.groupby(
    ["layer", "condition"]
).agg(
    mean_mae=("mae", "mean"),
    mean_rmse=("rmse", "mean"),
    mean_normalized_rmse=("normalized_rmse", "mean")
).reindex(
    pd.MultiIndex.from_product([
        LAYER_NAMES,
        ["defective", "reconstructed"]
    ], names=["layer", "condition"])
)

print("\n--- Paired Activation Error Summary ---")

print(error_summary.round(6).to_string())





AUDIT_DIR = Path("data/audit")

statistics_df.to_csv(
    AUDIT_DIR / "activation_statistics.csv",
    index=False
)

errors_df.to_csv(
    AUDIT_DIR / "activation_errors.csv",
    index=False
)

statistics_summary.to_csv(
    AUDIT_DIR / "activation_statistics_summary.csv"
)

error_summary.to_csv(
    AUDIT_DIR / "activation_error_summary.csv"
)

elapsed = time.perf_counter() - start_time

print("\n--- Analysis Completed ---")

print("Images processed:", total_images)

print("Activation statistics records:",
      len(statistics_df))

print("Paired error records:",
      len(errors_df))

print("Analysis time (seconds):",
      round(elapsed, 2))

print("Reports saved to:", AUDIT_DIR)




