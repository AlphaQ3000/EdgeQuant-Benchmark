import hashlib
import csv
from pathlib import Path
from PIL import Image, ImageDraw

DATASET_ROOT = Path("data/processed/food_11")

SPLITS = ["training", "validation", "evaluation"]


def calculate_pixel_hash(image_path):
    with Image.open(image_path) as image:
        image.load()

        hasher = hashlib.sha256()

        metadata = f"{image.mode}:{image.width}:{image.height}:"

        hasher.update(metadata.encode("utf-8"))
        hasher.update(image.tobytes())

        return hasher.hexdigest()



pixel_hashes = {}

for split in SPLITS:
    split_path = DATASET_ROOT / split

    print(f"Hashing decoded pixels in: {split}")

    for image_path in sorted(split_path.rglob("*.jpg")):

        pixel_hash = calculate_pixel_hash(image_path)

        if pixel_hash not in pixel_hashes:
            pixel_hashes[pixel_hash] = []

        pixel_hashes[pixel_hash].append(image_path)

print("\n--- Decoded-Pixel Audit ---")

print("Images inspected:",
      sum(len(paths) for paths in pixel_hashes.values()))

print("Unique pixel hashes:", len(pixel_hashes))



pixel_duplicate_groups = {}

for pixel_hash, paths in pixel_hashes.items():
    if len(paths) > 1:
        pixel_duplicate_groups[pixel_hash] = paths

print("Pixel duplicate groups:",
      len(pixel_duplicate_groups))

print("Images involved in pixel duplicate groups:",
      sum(len(paths) for paths in pixel_duplicate_groups.values()))

print("Redundant pixel-identical images:",
      sum(len(paths) - 1 for paths in pixel_duplicate_groups.values()))




print("\n--- Pixel Duplicate Group Details ---")

for group_id, (pixel_hash, paths) in enumerate(
        pixel_duplicate_groups.items(), start=1):

    splits = set()
    labels = set()

    print(f"\nGroup {group_id}:")
    print(f"Pixel hash: {pixel_hash}")

    for path in paths:
        relative_path = path.relative_to(DATASET_ROOT)

        splits.add(relative_path.parts[0])
        labels.add(relative_path.parts[1])

        print(f"  {relative_path}")

    print("Cross-split leakage:", len(splits) > 1)
    print("Label conflict:", len(labels) > 1)




AUDIT_DIR = Path("data/audit")
AUDIT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_WIDTH = 280
IMAGE_HEIGHT = 280
LABEL_HEIGHT = 60

ROW_HEIGHT = IMAGE_HEIGHT + LABEL_HEIGHT

sheet = Image.new(
    "RGB",
    (IMAGE_WIDTH * 2,
     ROW_HEIGHT * len(pixel_duplicate_groups)),
    "white"
)

draw = ImageDraw.Draw(sheet)


for row, paths in enumerate(pixel_duplicate_groups.values()):

    for column, path in enumerate(paths):

        with Image.open(path) as image:

            image.thumbnail((IMAGE_WIDTH, IMAGE_HEIGHT))

            x = column * IMAGE_WIDTH
            y = row * ROW_HEIGHT

            x_offset = (IMAGE_WIDTH - image.width) // 2
            y_offset = (IMAGE_HEIGHT - image.height) // 2

            sheet.paste(
                image,
                (x + x_offset, y + y_offset)
            )

        relative_path = path.relative_to(DATASET_ROOT)

        draw.text(
            (x + 5, y + IMAGE_HEIGHT + 5),
            f"Group {row + 1}\n{relative_path}",
            fill="black"
        )

output_path = AUDIT_DIR / "pixel_duplicate_comparison.png"

sheet.save(output_path)

print("\nComparison sheet saved to:", output_path)




QUARANTINE_ROOT = Path("data/quarantine/pixel_duplicates")

manifest_path = AUDIT_DIR / "pixel_duplicate_removal_plan.csv"

manifest_rows = []

for pixel_hash, paths in pixel_duplicate_groups.items():

    ordered_paths = sorted(paths)
    retained = ordered_paths[0]

    for path in ordered_paths[1:]:

        destination = (
            QUARANTINE_ROOT
            / path.relative_to(DATASET_ROOT)
        )

        manifest_rows.append([
            pixel_hash,
            str(retained),
            str(path),
            str(destination)
        ])

with manifest_path.open("w", newline="",
                        encoding="utf-8") as file:

    writer = csv.writer(file)

    writer.writerow([
        "pixel_sha256",
        "retained_image",
        "source_path",
        "quarantine_path"
    ])

    writer.writerows(manifest_rows)

print("\nManifest records:", len(manifest_rows))
print("Manifest saved to:", manifest_path)