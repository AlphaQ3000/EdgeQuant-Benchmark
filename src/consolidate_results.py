import pandas as pd

from pathlib import Path

REPORT_DIR = Path("reports")

EVALUATION_DIR = REPORT_DIR / "evaluation"

BENCHMARK_DIR = REPORT_DIR / "benchmark"

AUDIT_DIR = Path("data/audit")

OUTPUT_DIR = REPORT_DIR / "final"

OUTPUT_DIR.mkdir(
    parents=True, exist_ok=True
)



accuracy = pd.read_csv(
    EVALUATION_DIR / "overall_accuracy.csv"
)

quality = pd.read_csv(
    EVALUATION_DIR / "quality_slice_accuracy.csv",
    index_col=0
)

latency = pd.read_csv(
    BENCHMARK_DIR / "latency_summary.csv"
)

memory = pd.read_csv(
    BENCHMARK_DIR / "memory_summary.csv"
)

assert len(accuracy) == 4
assert len(latency) == 4
assert len(memory) == 4

assert len(quality) == 9



summary = accuracy.merge(
    latency,
    on="model",
    validate="one_to_one"
).merge(
    memory,
    on="model",
    validate="one_to_one"
)

assert len(summary) == 4

worst_slice_losses = {
    "fp32": 0.0
}

worst_slice_names = {
    "fp32": "Not applicable"
}

for name in summary["model"]:

    if name == "fp32":
        continue

    column = f"{name}_drop_pp"

    worst_slice_losses[name] = quality[column].max()

    worst_slice_names[name] = quality[column].idxmax()

summary["worst_slice_loss_pp"] = (
    summary["model"].map(worst_slice_losses)
)

summary["worst_quality_stratum"] = (
    summary["model"].map(worst_slice_names)
)



summary["accuracy_target_pass"] = (
    summary["accuracy_drop_pp"] <= 2.0
)

summary["slice_target_pass"] = (
    summary["worst_slice_loss_pp"] <= 4.0
)

summary["latency_target_pass"] = (
    summary["p95_ms"] <= 25.0
)

summary["memory_target_pass"] = (
    summary["incremental_rss_max_mb"] <= 20.0
)

target_columns = [
    "accuracy_target_pass",
    "slice_target_pass",
    "latency_target_pass",
    "memory_target_pass"
]

summary["all_targets_pass"] = (
    summary[target_columns].all(axis=1)
)

fp32_size = summary.loc[
    summary["model"] == "fp32",
    "model_size_mib"
].iloc[0]

summary["storage_reduction_pct"] = (
    1 - summary["model_size_mib"] / fp32_size
) * 100



defective_predictions = pd.read_csv(
    AUDIT_DIR / "defective_validation_predictions.csv"
)

corrected_predictions = pd.read_csv(
    AUDIT_DIR / "corrected_validation_predictions.csv"
)

defective_input = pd.read_csv(
    AUDIT_DIR / "defective_input_diagnostics.csv"
)

corrected_input = pd.read_csv(
    AUDIT_DIR / "corrected_input_diagnostics.csv"
)

assert (
    defective_predictions["image_path"].tolist()
    == corrected_predictions["image_path"].tolist()
)

assert (
    defective_input["image_path"].tolist()
    == corrected_input["image_path"].tolist()
)

assert len(defective_predictions) == 3111
assert len(defective_input) == 300

fp32_validation_accuracy = (
    defective_predictions["fp32_correct"].mean() * 100
)

defective_accuracy = (
    defective_predictions["int8_correct"].mean() * 100
)

corrected_accuracy = (
    corrected_predictions["int8_correct"].mean() * 100
)

defect_summary = pd.DataFrame([
    {
        "metric": "validation_accuracy_pct",
        "defective": defective_accuracy,
        "corrected": corrected_accuracy
    },
    {
        "metric": "accuracy_loss_pp",
        "defective": (
            fp32_validation_accuracy - defective_accuracy
        ),
        "corrected": (
            fp32_validation_accuracy - corrected_accuracy
        )
    },
    {
        "metric": "mean_input_clipping_pct",
        "defective": defective_input["clipping_pct"].mean(),
        "corrected": corrected_input["clipping_pct"].mean()
    },
    {
        "metric": "input_reconstruction_mae",
        "defective": (
            defective_input["reconstruction_mae"].mean()
        ),
        "corrected": (
            corrected_input["reconstruction_mae"].mean()
        )
    }
])



summary.to_csv(
    OUTPUT_DIR / "consolidated_model_comparison.csv",
    index=False
)

defect_summary.to_csv(
    OUTPUT_DIR / "defect_correction_summary.csv",
    index=False
)

display_columns = [
    "model",
    "accuracy_pct",
    "macro_class_accuracy_pct",
    "accuracy_drop_pp",
    "worst_slice_loss_pp",
    "mean_ms",
    "p95_ms",
    "incremental_rss_median_mib",
    "incremental_rss_max_mb",
    "model_size_mib",
    "all_targets_pass"
]

print("\n--- Final Consolidated Model Comparison ---")

print(
    summary[display_columns]
    .round(4)
    .to_string(index=False)
)

print("\n--- Defect Correction Summary ---")

print(
    defect_summary.round(6).to_string(index=False)
)

print("\nFinal reports saved to:", OUTPUT_DIR)



