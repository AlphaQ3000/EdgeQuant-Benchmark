import csv
import imagehash
from pathlib import Path
from PIL import Image
from collections import Counter
from itertools import combinations

DATASET_ROOT = Path("data/processed/food_11")

SPLITS = ["training", "validation", "evaluation"]

HASH_SIZE = 8
DISTANCE_THRESHOLD = 6


def calculate_phash(file_path):
    with Image.open(file_path) as image:
        hash_value = imagehash.phash(
            image, hash_size=HASH_SIZE
        )

        return int(str(hash_value), 16)



split_hashes = {}

for split in SPLITS:
    split_hashes[split] = []

    print(f"Generating pHashes: {split}")

    split_path = DATASET_ROOT / split

    for image_path in sorted(split_path.rglob("*.jpg")):

        hash_value = calculate_phash(image_path)

        split_hashes[split].append(
            (image_path, hash_value)
        )

    print("Images hashed:", len(split_hashes[split]))


AUDIT_DIR = Path("data/audit")
AUDIT_DIR.mkdir(parents=True, exist_ok=True)

report_path = AUDIT_DIR / "perceptual_candidates.csv"

distance_counts = Counter()
split_pair_counts = Counter()

total_comparisons = 0
candidate_count = 0
cross_label_candidates = 0


with report_path.open("w", newline="",
                      encoding="utf-8") as file:

    writer = csv.writer(file)

    writer.writerow([
        "split_a",
        "split_b",
        "image_a",
        "image_b",
        "class_a",
        "class_b",
        "distance"
    ])

    for split_a, split_b in combinations(SPLITS, 2):

        print(f"\nComparing: {split_a} vs {split_b}")

        for path_a, hash_a in split_hashes[split_a]:

            for path_b, hash_b in split_hashes[split_b]:

                distance = (hash_a ^ hash_b).bit_count()

                total_comparisons += 1

                if distance <= DISTANCE_THRESHOLD:

                    class_a = path_a.parent.name
                    class_b = path_b.parent.name

                    writer.writerow([
                        split_a,
                        split_b,
                        str(path_a),
                        str(path_b),
                        class_a,
                        class_b,
                        distance
                    ])

                    candidate_count += 1

                    distance_counts[distance] += 1

                    split_pair_counts[(split_a, split_b)] += 1

                    if class_a != class_b:
                        cross_label_candidates += 1





print("\n--- Perceptual Audit Summary ---")

print("Total comparisons:", total_comparisons)
print("Candidate pairs:", candidate_count)
print("Cross-label candidates:", cross_label_candidates)

print("\nCandidates by Hamming distance:")

for distance in range(DISTANCE_THRESHOLD + 1):
    print(f"Distance {distance}: {distance_counts[distance]}")

print("\nCandidates by split combination:")

for combination, count in split_pair_counts.most_common():
    print(f"{combination}: {count}")

print("\nReport saved to:", report_path)






