import csv
from pathlib import Path

DATASET_ROOT = Path("data/processed/food_11")
QUARANTINE_ROOT = Path("data/quarantine")

SPLITS = ["training", "validation", "evaluation"]

active_count = 0

print("--- Final Dataset Verification ---")

for split in SPLITS:

    count = len(list(
        (DATASET_ROOT / split).rglob("*.jpg")
    ))

    active_count += count

    print(f"{split}: {count}")

quarantined_count = 0

print("\n--- Quarantine Verification ---")

for category in [
    "exact_duplicates",
    "pixel_duplicates",
    "near_duplicates"
]:

    count = len(list(
        (QUARANTINE_ROOT / category).rglob("*.jpg")
    ))

    quarantined_count += count

    print(f"{category}: {count}")

print("\nActive images:", active_count)
print("Quarantined images:", quarantined_count)
print("Total accounted images:",
      active_count + quarantined_count)



REPORT = Path("data/audit/perceptual_candidates.csv")

with REPORT.open("r", encoding="utf-8", newline="") as file:
    candidates = list(csv.DictReader(file))

remaining_confirmed_pairs = 0
retained_false_positives = 0

for candidate in candidates:

    image_a = Path(candidate["image_a"])
    image_b = Path(candidate["image_b"])

    both_active = image_a.is_file() and image_b.is_file()

    if int(candidate["distance"]) == 0:

        if both_active:
            remaining_confirmed_pairs += 1

    elif both_active:
        retained_false_positives += 1

print("\n--- Perceptual Leakage Verification ---")

print("Remaining confirmed duplicate pairs:",
      remaining_confirmed_pairs)

print("False-positive pairs retained:",
      retained_false_positives)


