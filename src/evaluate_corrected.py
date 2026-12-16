import json
import numpy as np
import pandas as pd
import tensorflow as tf
import time

from pathlib import Path
from preprocessing import preprocess_image

FP32_MODEL = Path(
    "models/mobilenetv2_food11_fp32.tflite"
)

INT8_MODEL = Path(
    "models/mobilenetv2_food11_int8_corrected.tflite"
)

METADATA = Path(
    "data/audit/image_quality_stratified.csv"
)

CLASS_MAPPING = Path(
    "data/audit/class_mapping.json"
)

with CLASS_MAPPING.open() as file:
    class_mapping = json.load(file)

df = pd.read_csv(METADATA)

validation_df = df[
    df["split"] == "validation"
].reset_index(drop=True)

validation_df["label"] = validation_df[
    "class"
].map(class_mapping)

assert validation_df["label"].notna().all()
assert validation_df["image_path"].is_unique
assert len(validation_df) == 3111



def initialize_interpreter(model_path):

    interpreter = tf.lite.Interpreter(
        model_path=str(model_path),
        num_threads=1
    )

    interpreter.allocate_tensors()

    return (
        interpreter,
        interpreter.get_input_details()[0],
        interpreter.get_output_details()[0]
    )


fp32_interpreter, fp32_input, fp32_output = (
    initialize_interpreter(FP32_MODEL)
)

int8_interpreter, int8_input, int8_output = (
    initialize_interpreter(INT8_MODEL)
)

assert fp32_input["dtype"] == np.float32
assert fp32_output["dtype"] == np.float32

assert int8_input["dtype"] == np.int8
assert int8_output["dtype"] == np.int8



def predict_fp32(image):

    fp32_interpreter.set_tensor(
        fp32_input["index"], image
    )

    fp32_interpreter.invoke()

    probabilities = fp32_interpreter.get_tensor(
        fp32_output["index"]
    )[0]

    return probabilities



def predict_int8(image):

    input_scale, input_zero_point = (
        int8_input["quantization"]
    )

    output_scale, output_zero_point = (
        int8_output["quantization"]
    )

    assert input_scale > 0
    assert output_scale > 0

    raw_quantized = np.rint(
        image.astype(np.float64) / input_scale
    ) + input_zero_point

    quantized = np.clip(
        raw_quantized, -128, 127
    ).astype(np.int8)

    int8_interpreter.set_tensor(
        int8_input["index"], quantized
    )

    int8_interpreter.invoke()

    output = int8_interpreter.get_tensor(
        int8_output["index"]
    )[0]

    probabilities = output_scale * (
        output.astype(np.float32)
        - output_zero_point
    )

    return probabilities


results = []

start_time = time.perf_counter()

total_images = len(validation_df)

print("\n--- Paired Validation Evaluation ---")

for index, record in enumerate(
    validation_df.to_dict("records"),
    start=1
):

    image = preprocess_image(
        record["image_path"]
    )

    image = np.expand_dims(image, axis=0)

    fp32_probabilities = predict_fp32(image)

    int8_probabilities = predict_int8(image)

    assert fp32_probabilities.shape == (11,)
    assert int8_probabilities.shape == (11,)

    assert np.isfinite(fp32_probabilities).all()
    assert np.isfinite(int8_probabilities).all()

    fp32_prediction = int(
        np.argmax(fp32_probabilities)
    )

    int8_prediction = int(
        np.argmax(int8_probabilities)
    )

    label = int(record["label"])

    results.append({
        "image_path": record["image_path"],
        "class": record["class"],
        "quality_stratum": record["quality_stratum"],
        "label": label,
        "fp32_prediction": fp32_prediction,
        "int8_prediction": int8_prediction,
        "fp32_correct": int(fp32_prediction == label),
        "int8_correct": int(int8_prediction == label),
        "prediction_agreement": int(
            fp32_prediction == int8_prediction
        ),
        "probability_mae": np.mean(
            np.abs(
                fp32_probabilities
                - int8_probabilities
            )
        )
    })

    if index % 250 == 0 or index == total_images:

        print(
            f"Processed {index}/{total_images} images",
            flush=True
        )



results_df = pd.DataFrame(results)

assert len(results_df) == total_images

fp32_accuracy = (
    results_df["fp32_correct"].mean() * 100
)

int8_accuracy = (
    results_df["int8_correct"].mean() * 100
)

accuracy_drop = fp32_accuracy - int8_accuracy

agreement = (
    results_df["prediction_agreement"].mean() * 100
)

print("\n--- Overall Validation Performance ---")

print("Images evaluated:", len(results_df))

print("FP32 accuracy (%):",
      round(fp32_accuracy, 4))

print("Corrected INT8 accuracy (%):",
      round(int8_accuracy, 4))

print("Accuracy drop (percentage points):",
      round(accuracy_drop, 4))

print("Prediction agreement (%):",
      round(agreement, 4))

print("Mean probability MAE:",
      results_df["probability_mae"].mean())



slice_summary = results_df.groupby(
    "quality_stratum"
).agg(
    images=("image_path", "count"),
    fp32_accuracy=("fp32_correct", "mean"),
    int8_accuracy=("int8_correct", "mean"),
    prediction_agreement=("prediction_agreement", "mean")
)

percentage_columns = [
    "fp32_accuracy",
    "int8_accuracy",
    "prediction_agreement"
]

slice_summary[percentage_columns] *= 100

slice_summary["accuracy_drop_pp"] = (
    slice_summary["fp32_accuracy"]
    - slice_summary["int8_accuracy"]
)

print("\n--- Quality Slice Performance ---")

print(slice_summary.round(4).to_string())




AUDIT_DIR = Path("data/audit")

results_df.to_csv(
    AUDIT_DIR / "corrected_validation_predictions.csv",
    index=False
)

slice_summary.to_csv(
    AUDIT_DIR / "corrected_validation_slices.csv"
)

elapsed = time.perf_counter() - start_time

print("\n--- Evaluation Completed ---")

print("Total evaluation time (seconds):",
      round(elapsed, 2))

print("Reports saved to:", AUDIT_DIR)




DEFECTIVE_ACCURACY = 52.94117647058824

accuracy_recovered = (
    int8_accuracy - DEFECTIVE_ACCURACY
)

original_accuracy_loss = (
    fp32_accuracy - DEFECTIVE_ACCURACY
)

recovery_pct = (
    accuracy_recovered
    / original_accuracy_loss
) * 100

print("\n--- Classification Recovery ---")

print("Accuracy recovered (percentage points):",
      round(accuracy_recovered, 4))

print("Original accuracy loss recovered (%):",
      round(recovery_pct, 4))

print("Remaining accuracy drop (percentage points):",
      round(accuracy_drop, 4))

print("Worst quality-slice accuracy drop:",
      round(slice_summary["accuracy_drop_pp"].max(), 4))

print("Worst affected quality stratum:",
      slice_summary["accuracy_drop_pp"].idxmax())