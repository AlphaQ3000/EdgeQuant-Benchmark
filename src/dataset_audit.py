#Directory structure verification
#Class distribution analysis
#Image readability verification
#Color mode verification
#Image format verification
#Resolution and aspect ratio analysis


from pathlib import Path
from collections import Counter
from PIL import Image

DATASET_ROOT = Path("data/processed/food_11")

SPLITS = ["training", "validation", "evaluation"]

resolution_counts = Counter()
mode_counts = Counter()
format_counts = Counter()

corrupted_images = []

for split in SPLITS:
    split_path = DATASET_ROOT / split

    print(f"\nSplit: {split}")

    if not split_path.is_dir():
        print("Directory not found!")
        continue

    for class_dir in sorted(split_path.iterdir()):
        if class_dir.is_dir():
            images = list(class_dir.glob("*.jpg"))
            image_count = len(images)

            print(f"{class_dir.name}: {image_count}")

            for image_path in images:
                try:
                    with Image.open(image_path) as image:
                        image.load()

                        resolution_counts[image.size] += 1
                        mode_counts[image.mode] += 1
                        format_counts[image.format] += 1

                except (OSError, ValueError) as error:
                    corrupted_images.append((str(image_path), str(error)))

print("\n--- Image Integrity Summary ---")

print("\nColour modes:")
print(mode_counts)

print("\nImage formats:")
print(format_counts)

print("\nAll resolutions by frequency:")

for resolution, count in resolution_counts.most_common():
    print(f"{resolution}: {count}")

print("\nUnique resolutions:", len(resolution_counts))
print("Unreadable images:", len(corrupted_images))
