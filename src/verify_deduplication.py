import hashlib
from pathlib import Path
from collections import Counter

DATASET_ROOT = Path("data/processed/food_11")
QUARANTINE_ROOT = Path("data/quarantine/exact_duplicates")

SPLITS = ["training", "validation", "evaluation"]


hash_counts = Counter()
split_counts = Counter()

for split in SPLITS:
    split_path = DATASET_ROOT / split

    for image_path in split_path.rglob("*.jpg"):

        file_hash = hashlib.sha256(
            image_path.read_bytes()
        ).hexdigest()

        hash_counts[file_hash] += 1
        split_counts[split] += 1


total_images = sum(split_counts.values())
unique_hashes = len(hash_counts)

remaining_duplicates = sum(
    count - 1 for count in hash_counts.values()
)

quarantined_images = len(
    list(QUARANTINE_ROOT.rglob("*.jpg"))
)

print("--- Post-Quarantine Verification ---")

for split in SPLITS:
    print(f"{split}: {split_counts[split]}")

print("\nActive images:", total_images)
print("Unique hashes:", unique_hashes)
print("Remaining redundant copies:", remaining_duplicates)
print("Quarantined images:", quarantined_images)

print("Total accounted images:",
      total_images + quarantined_images)