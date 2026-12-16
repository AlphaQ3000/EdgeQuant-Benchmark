import csv
from pathlib import Path
from PIL import Image, ImageDraw

REPORT = Path("data/audit/perceptual_candidates.csv")

OUTPUT = Path("data/audit/perceptual_comparison.png")

DATASET_ROOT = Path("data/processed/food_11")


with REPORT.open("r", encoding="utf-8", newline="") as file:
    candidates = list(csv.DictReader(file))

candidates.sort(key=lambda row: int(row["distance"]))

print("Candidate pairs:", len(candidates))


CELL_WIDTH = 350
IMAGE_HEIGHT = 300
LABEL_HEIGHT = 80

ROW_HEIGHT = IMAGE_HEIGHT + LABEL_HEIGHT

sheet = Image.new(
    "RGB",
    (CELL_WIDTH * 2, ROW_HEIGHT * len(candidates)),
    "white"
)

draw = ImageDraw.Draw(sheet)


for row, candidate in enumerate(candidates):

    for column, key in enumerate(["image_a", "image_b"]):

        path = Path(candidate[key])

        x = column * CELL_WIDTH
        y = row * ROW_HEIGHT

        with Image.open(path) as image:

            image.thumbnail((CELL_WIDTH - 10, IMAGE_HEIGHT))

            x_offset = (CELL_WIDTH - image.width) // 2
            y_offset = (IMAGE_HEIGHT - image.height) // 2

            sheet.paste(
                image,
                (x + x_offset, y + y_offset)
            )

        relative_path = path.relative_to(DATASET_ROOT)

        draw.text(
            (x + 5, y + IMAGE_HEIGHT + 5),
            f"Pair {row + 1} | Distance: {candidate['distance']}\n"
            f"{relative_path}",
            fill="black"
        )

    if candidate["class_a"] != candidate["class_b"]:

        draw.text(
            (5, row * ROW_HEIGHT + IMAGE_HEIGHT + 40),
            "CROSS-LABEL CANDIDATE",
            fill="red"
        )



sheet.save(OUTPUT)

print("Comparison sheet saved to:", OUTPUT)



