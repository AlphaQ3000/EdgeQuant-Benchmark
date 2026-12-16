import pandas as pd
import json
from pathlib import Path

METRICS_PATH = Path("data/audit/image_quality_metrics.csv")

df = pd.read_csv(METRICS_PATH)

training_df = df[df["split"] == "training"].copy()

print("Total records:", len(df))
print("Training records:", len(training_df))
print("Missing values:", df.isna().sum().sum())


metrics = ["brightness", "contrast"]

print("\n--- Training Image Quality Statistics ---")

print(training_df[metrics].describe().round(2))


percentiles = [
    0.05,
    0.10,
    0.20,
    0.25,
    1 / 3,
    0.50,
    2 / 3,
    0.75,
    0.80,
    0.90,
    0.95
]

print("\n--- Training Image Quality Percentiles ---")

print(
    training_df[metrics]
    .quantile(percentiles)
    .round(2)
)



brightness_lower = training_df["brightness"].quantile(1 / 3)
brightness_upper = training_df["brightness"].quantile(2 / 3)

contrast_lower = training_df["contrast"].quantile(1 / 3)
contrast_upper = training_df["contrast"].quantile(2 / 3)



training_df["brightness_category"] = pd.cut(
    training_df["brightness"],
    bins=[
        -float("inf"),
        brightness_lower,
        brightness_upper,
        float("inf")
    ],
    labels=["Dark", "Medium", "Bright"]
)

training_df["contrast_category"] = pd.cut(
    training_df["contrast"],
    bins=[
        -float("inf"),
        contrast_lower,
        contrast_upper,
        float("inf")
    ],
    labels=["Low", "Medium", "High"]
)


stratum_counts = pd.crosstab(
    training_df["brightness_category"],
    training_df["contrast_category"],
    margins=True,
    margins_name="Total"
)

print("\n--- Training Image Quality Strata ---")
print(stratum_counts)

print("\n--- Brightness-Contrast Correlation ---")

print(
    training_df[["brightness", "contrast"]]
    .corr()
    .round(4)
)



thresholds = {
    "source_split": "training",
    "method": "tertiles",
    "brightness": {
        "lower": float(brightness_lower),
        "upper": float(brightness_upper)
    },
    "contrast": {
        "lower": float(contrast_lower),
        "upper": float(contrast_upper)
    }
}

THRESHOLDS_PATH = Path(
    "data/audit/image_quality_thresholds.json"
)

with THRESHOLDS_PATH.open("w", encoding="utf-8") as file:
    json.dump(thresholds, file, indent=4)

print("\nThresholds saved to:", THRESHOLDS_PATH)


df["brightness_category"] = pd.cut(
    df["brightness"],
    bins=[
        -float("inf"),
        brightness_lower,
        brightness_upper,
        float("inf")
    ],
    labels=["Dark", "Medium", "Bright"]
)

df["contrast_category"] = pd.cut(
    df["contrast"],
    bins=[
        -float("inf"),
        contrast_lower,
        contrast_upper,
        float("inf")
    ],
    labels=["Low", "Medium", "High"]
)


df["quality_stratum"] = (
    df["brightness_category"].astype(str)
    + "_"
    + df["contrast_category"].astype(str)
)



assert len(df) == 15994

assert df[
    ["brightness_category", "contrast_category"]
].notna().all().all()

print("\n--- Quality Strata Across Dataset Splits ---")

print(pd.crosstab(
    df["quality_stratum"],
    df["split"],
    margins=True
))

OUTPUT = Path(
    "data/audit/image_quality_stratified.csv"
)

df.to_csv(OUTPUT, index=False)

print("\nRecords exported:", len(df))
print("Stratified metadata saved to:", OUTPUT)



