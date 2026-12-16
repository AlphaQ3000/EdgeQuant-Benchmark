import csv
import numpy as np
from pathlib import Path
from PIL import Image

DATASET_ROOT = Path("data/processed/food_11")

SPLITS = ["training", "validation", "evaluation"]

OUTPUT = Path("data/audit/image_quality_metrics.csv")



def calculate_image_quality(file_path):

    with Image.open(file_path) as image:

        grayscale = image.convert("L")

        pixels = np.array(grayscale)

        brightness = float(np.mean(pixels))
        contrast = float(np.std(pixels))

    return brightness, contrast




total_processed = 0

with OUTPUT.open("w", newline="", encoding="utf-8") as file:

    writer = csv.writer(file)

    writer.writerow([
        "image_path",
        "split",
        "class",
        "brightness",
        "contrast"
    ])

    for split in SPLITS:

        print(f"\nProcessing: {split}")

        split_count = 0

        for image_path in sorted(
            (DATASET_ROOT / split).rglob("*.jpg")
        ):

            brightness, contrast = calculate_image_quality(
                image_path
            )

            writer.writerow([
                str(image_path),
                split,
                image_path.parent.name,
                brightness,
                contrast
            ])

            split_count += 1
            total_processed += 1

        print("Images processed:", split_count)

print("\nTotal images processed:", total_processed)
print("Metrics saved to:", OUTPUT)




