import json
import numpy as np
import pandas as pd
import tensorflow as tf
import time

from pathlib import Path
from preprocessing import preprocess_image

METADATA = Path(
    "data/audit/image_quality_stratified.csv"
)

CLASS_MAPPING = Path(
    "data/audit/class_mapping.json"
)

OUTPUT_DIR = Path("reports/evaluation")

OUTPUT_DIR.mkdir(
    parents=True, exist_ok=True
)

MODELS = {
    "fp32": Path(
        "models/mobilenetv2_food11_fp32.tflite"
    ),
    "random": Path(
        "models/mobilenetv2_food11_int8_corrected.tflite"
    ),
    "class_balanced": Path(
        "models/mobilenetv2_food11_int8_class_balanced.tflite"
    ),
    "quality_stratified": Path(
        "models/mobilenetv2_food11_int8_quality_stratified.tflite"
    )
}



with CLASS_MAPPING.open() as file:

    class_mapping = json.load(file)

df = pd.read_csv(METADATA)

evaluation_df = df[
    df["split"] == "evaluation"
].sort_values("image_path").reset_index(drop=True)

evaluation_df["label"] = evaluation_df[
    "class"
].map(class_mapping)

assert len(evaluation_df) == 3343
assert evaluation_df["image_path"].is_unique
assert evaluation_df["label"].notna().all()

assert evaluation_df["class"].nunique() == 11
assert evaluation_df["quality_stratum"].nunique() == 9

print("\n--- Final Evaluation Dataset ---")

print("Images:", len(evaluation_df))
print("Classes:", evaluation_df["class"].nunique())
print("Quality strata:",
      evaluation_df["quality_stratum"].nunique())



class TFLitePredictor:

    def __init__(self, model_path):

        self.interpreter = tf.lite.Interpreter(
            model_path=str(model_path),
            num_threads=1
        )

        self.interpreter.allocate_tensors()

        self.input_details = (
            self.interpreter.get_input_details()[0]
        )

        self.output_details = (
            self.interpreter.get_output_details()[0]
        )

        self.input_dtype = self.input_details["dtype"]

        self.output_dtype = self.output_details["dtype"]

        assert self.input_dtype in (
            np.float32, np.int8
        )

        assert self.output_dtype == self.input_dtype

        assert tuple(self.input_details["shape"]) == (
            1, 224, 224, 3
        )

        assert tuple(self.output_details["shape"]) == (
            1, 11
        )

    def predict(self, image):

        if self.input_dtype == np.int8:

            scale, zero_point = (
                self.input_details["quantization"]
            )

            assert scale > 0

            raw = np.rint(
                image.astype(np.float64) / scale
            ) + zero_point

            input_tensor = np.clip(
                raw, -128, 127
            ).astype(np.int8)

        else:

            input_tensor = image.astype(np.float32)

        self.interpreter.set_tensor(
            self.input_details["index"],
            input_tensor
        )

        self.interpreter.invoke()

        output = self.interpreter.get_tensor(
            self.output_details["index"]
        )[0]

        if self.output_dtype == np.int8:

            scale, zero_point = (
                self.output_details["quantization"]
            )

            assert scale > 0

            output = scale * (
                output.astype(np.float32)
                - zero_point
            )

        assert output.shape == (11,)
        assert np.isfinite(output).all()

        return output



predictors = {}

print("\n--- Initializing Models ---")

for name, path in MODELS.items():

    assert path.is_file()

    predictors[name] = TFLitePredictor(path)

    print(
        name,
        "Input dtype:",
        predictors[name].input_dtype
    )



results = []

start_time = time.perf_counter()

total_images = len(evaluation_df)

print("\n--- Comparative Evaluation ---")

for index, record in enumerate(
    evaluation_df.to_dict("records"),
    start=1
):

    image = preprocess_image(
        record["image_path"]
    )

    image = np.expand_dims(image, axis=0)

    label = int(record["label"])

    predictions = {}

    for name, predictor in predictors.items():

        predictions[name] = predictor.predict(
            image
        )

    reference = predictions["fp32"]

    reference_class = int(np.argmax(reference))

    row = {
        "image_path": record["image_path"],
        "class": record["class"],
        "quality_stratum": record["quality_stratum"],
        "label": label
    }

    for name, probabilities in predictions.items():

        predicted_class = int(
            np.argmax(probabilities)
        )

        row[f"{name}_prediction"] = predicted_class

        row[f"{name}_correct"] = int(
            predicted_class == label
        )

        row[f"{name}_agreement"] = int(
            predicted_class == reference_class
        )

        row[f"{name}_probability_mae"] = float(
            np.mean(
                np.abs(probabilities - reference)
            )
        )

    results.append(row)

    if index % 250 == 0 or index == total_images:

        print(
            f"Processed {index}/{total_images} images",
            flush=True
        )




results_df = pd.DataFrame(results)

assert len(results_df) == total_images
assert results_df["image_path"].is_unique

fp32_accuracy = (
    results_df["fp32_correct"].mean() * 100
)

summary_records = []

for name, path in MODELS.items():

    accuracy = (
        results_df[f"{name}_correct"].mean() * 100
    )

    class_accuracy = results_df.groupby(
        "class"
    )[f"{name}_correct"].mean()

    summary_records.append({
        "model": name,
        "images": total_images,
        "correct_predictions": int(
            results_df[f"{name}_correct"].sum()
        ),
        "accuracy_pct": accuracy,
        "macro_class_accuracy_pct": (
            class_accuracy.mean() * 100
        ),
        "accuracy_drop_pp": (
            fp32_accuracy - accuracy
        ),
        "agreement_pct": (
            results_df[f"{name}_agreement"].mean()
            * 100
        ),
        "probability_mae": (
            results_df[f"{name}_probability_mae"].mean()
        ),
        "model_size_mib": (
            path.stat().st_size / (1024 ** 2)
        )
    })

summary_df = pd.DataFrame(summary_records)

print("\n--- Overall Evaluation Performance ---")

print(
    summary_df.round(6).to_string(index=False)
)


def grouped_evaluation(group_column):

    grouped = results_df.groupby(group_column)

    summary = grouped.size().to_frame("images")

    for name in MODELS:

        summary[f"{name}_accuracy"] = (
            grouped[f"{name}_correct"].mean()
            * 100
        )

        if name != "fp32":

            summary[f"{name}_drop_pp"] = (
                summary["fp32_accuracy"]
                - summary[f"{name}_accuracy"]
            )

    return summary



quality_summary = grouped_evaluation(
    "quality_stratum"
)

print("\n--- Quality Slice Performance ---")

print(
    quality_summary.round(4).to_string()
)


class_summary = grouped_evaluation(
    "class"
)

print("\n--- Class-Level Performance ---")

print(
    class_summary.round(4).to_string()
)



print("\n--- Accuracy Acceptance Targets ---")

for name in MODELS:

    if name == "fp32":
        continue

    overall_drop = summary_df.loc[
        summary_df["model"] == name,
        "accuracy_drop_pp"
    ].iloc[0]

    worst_slice_drop = quality_summary[
        f"{name}_drop_pp"
    ].max()

    worst_slice = quality_summary[
        f"{name}_drop_pp"
    ].idxmax()

    overall_pass = overall_drop <= 2.0

    slice_pass = worst_slice_drop <= 4.0

    print(f"\n{name.upper()}")

    print("Overall accuracy loss:",
          round(overall_drop, 4), "pp")

    print("Worst quality-slice loss:",
          round(worst_slice_drop, 4), "pp")

    print("Worst quality stratum:", worst_slice)

    print("Overall accuracy target:",
          "PASS" if overall_pass else "FAIL")

    print("Quality-slice target:",
          "PASS" if slice_pass else "FAIL")



results_df.to_csv(
    OUTPUT_DIR / "comparative_predictions.csv",
    index=False
)

summary_df.to_csv(
    OUTPUT_DIR / "overall_accuracy.csv",
    index=False
)

quality_summary.to_csv(
    OUTPUT_DIR / "quality_slice_accuracy.csv"
)

class_summary.to_csv(
    OUTPUT_DIR / "class_accuracy.csv"
)

elapsed = time.perf_counter() - start_time

print("\n--- Evaluation Completed ---")

print("Images evaluated:", total_images)

print("Model inference executions:",
      total_images * len(MODELS))

print("Total evaluation time (seconds):",
      round(elapsed, 2))

print("Reports saved to:", OUTPUT_DIR)



