import pandas as pd
from pathlib import Path

METADATA_PATH = Path(
    "data/audit/image_quality_stratified.csv"
)

CALIBRATION_DIR = Path("data/calibration")

CALIBRATION_SIZE = 300
SEED = 42

CALIBRATION_DIR.mkdir(parents=True, exist_ok=True)



df = pd.read_csv(METADATA_PATH)

training_df = df[
    df["split"] == "training"
].sort_values("image_path")

calibration_df = training_df.sample(
    n=CALIBRATION_SIZE,
    replace=False,
    random_state=SEED
).reset_index(drop=True)



assert len(calibration_df) == CALIBRATION_SIZE

assert calibration_df["image_path"].is_unique

assert calibration_df["split"].eq("training").all()

assert calibration_df["image_path"].apply(
    lambda path: Path(path).is_file()
).all()

print("--- Calibration Dataset Verification ---")

print("Available training images:", len(training_df))
print("Selected calibration images:", len(calibration_df))
print("Unique images:", calibration_df["image_path"].nunique())

print("All validation checks passed.")



print("\n--- Calibration Class Distribution ---")

print(
    calibration_df["class"]
    .value_counts()
    .sort_index()
)

print("\n--- Calibration Quality Distribution ---")

print(
    calibration_df["quality_stratum"]
    .value_counts()
    .sort_index()
)

print("\n--- Calibration Quality Statistics ---")

print(
    calibration_df[["brightness", "contrast"]]
    .describe()
    .round(2)
)


OUTPUT = CALIBRATION_DIR / "diagnostic_samples.csv"

calibration_df.to_csv(OUTPUT, index=False)

print("\nCalibration manifest saved to:", OUTPUT)




