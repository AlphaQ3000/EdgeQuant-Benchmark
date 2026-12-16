import hashlib
from pathlib import Path
from collections import Counter
from PIL import Image

DATASET_ROOT = Path("data/processed/food_11")

QUARANTINE_ROOT = Path("data/quarantine")

SPLITS = ["training", "validation", "evaluation"]


def calculate_pixel_hash(image_path):
    with Image.open(image_path) as image:
        image.load()

        hasher = hashlib.sha256()

        metadata = f"{image.mode}:{image.width}:{image.height}:"

        hasher.update(metadata.encode("utf-8"))
        hasher.update(image.tobytes())

        return hasher.hexdigest()


pixel_hash_counts = Counter()
split_counts = Counter()

for split in SPLITS:
    split_path = DATASET_ROOT / split

    for image_path in split_path.rglob("*.jpg"):
        pixel_hash = calculate_pixel_hash(image_path)

        pixel_hash_counts[pixel_hash] += 1
        split_counts[split] += 1


total_images = sum(split_counts.values())

remaining_duplicates = sum(
    count - 1 for count in pixel_hash_counts.values()
)

exact_quarantined = len(list(
    (QUARANTINE_ROOT / "exact_duplicates").rglob("*.jpg")
))

pixel_quarantined = len(list(
    (QUARANTINE_ROOT / "pixel_duplicates").rglob("*.jpg")
))

print("--- Pixel Deduplication Verification ---")

for split in SPLITS:
    print(f"{split}: {split_counts[split]}")

print("\nActive images:", total_images)
print("Unique pixel hashes:", len(pixel_hash_counts))
print("Remaining pixel duplicates:", remaining_duplicates)

print("\nExact duplicates quarantined:", exact_quarantined)
print("Pixel duplicates quarantined:", pixel_quarantined)

print("Total accounted images:",
      total_images + exact_quarantined + pixel_quarantined)

