import hashlib
import csv
from pathlib import Path
from collections import Counter


DATASET_ROOT = Path("data/processed/food_11")

SPLITS = ["training", "validation", "evaluation"]


def calculate_hash(image_path):
    image_bytes = image_path.read_bytes()
    return hashlib.sha256(image_bytes).hexdigest()

image_hashes = {}

for split in SPLITS:
    split_path = DATASET_ROOT / split

    print(f"Hashing images in: {split}")

    for image_path in sorted(split_path.rglob("*.jpg")):
        file_hash = calculate_hash(image_path)

        if file_hash not in image_hashes:
            image_hashes[file_hash] = []

        image_hashes[file_hash].append(image_path)

print("\nUnique hashes:", len(image_hashes))



duplicate_groups = {}

for file_hash, paths in image_hashes.items():
    if len(paths) > 1:
        duplicate_groups[file_hash] = paths

print("Duplicate groups:", len(duplicate_groups))

print("Images involved in duplicate groups:",
      sum(len(paths) for paths in duplicate_groups.values()))

print("Redundant copies:",
      sum(len(paths) - 1 for paths in duplicate_groups.values()))



cross_split_groups = {}
within_split_groups = {}
label_conflicts = {}

for file_hash, paths in duplicate_groups.items():

    splits = set()
    labels = set()

    for path in paths:
        relative_path = path.relative_to(DATASET_ROOT)

        splits.add(relative_path.parts[0])
        labels.add(relative_path.parts[1])

    if len(splits) > 1:
        cross_split_groups[file_hash] = paths
    else:
        within_split_groups[file_hash] = paths

    if len(labels) > 1:
        label_conflicts[file_hash] = paths

print("\n--- Duplicate Classification ---")

print("Cross-split duplicate groups:", len(cross_split_groups))
print("Within-split duplicate groups:", len(within_split_groups))
print("Conflicting-label groups:", len(label_conflicts))



split_combinations = Counter()

for file_hash, paths in cross_split_groups.items():

    splits = set()

    for path in paths:
        relative_path = path.relative_to(DATASET_ROOT)
        splits.add(relative_path.parts[0])

    combination = tuple(sorted(splits))

    split_combinations[combination] += 1

print("\n--- Leakage by Split Combination ---")

for combination, count in split_combinations.most_common():
    print(f"{combination}: {count}")



class_leakage_counts = Counter()

for paths in cross_split_groups.values():

    class_name = paths[0].relative_to(DATASET_ROOT).parts[1]

    class_leakage_counts[class_name] += 1

print("\n--- Cross-Split Leakage by Class ---")

for class_name, count in class_leakage_counts.most_common():
    print(f"{class_name}: {count}")



split_priority = {
    "evaluation": 0,
    "validation": 1,
    "training": 2
}

removal_candidates = []

for paths in duplicate_groups.values():

    ordered_paths = sorted(
        paths,
        key=lambda path: (
            split_priority[path.relative_to(DATASET_ROOT).parts[0]],
            str(path)
        )
    )

    removal_candidates.extend(ordered_paths[1:])

print("\n--- Proposed Duplicate Removal ---")
print("Files to quarantine:", len(removal_candidates))




removal_by_split = Counter()
removal_by_class = Counter()

for path in removal_candidates:
    relative_path = path.relative_to(DATASET_ROOT)

    split_name = relative_path.parts[0]
    class_name = relative_path.parts[1]

    removal_by_split[split_name] += 1
    removal_by_class[(split_name, class_name)] += 1

print("\n--- Proposed Removals by Split ---")

for split in SPLITS:
    print(f"{split}: {removal_by_split[split]}")




print("\n--- Projected Dataset Distribution ---")

for split in SPLITS:
    split_path = DATASET_ROOT / split

    print(f"\nSplit: {split}")

    split_total = 0

    for class_dir in sorted(split_path.iterdir()):
        if class_dir.is_dir():
            original = len(list(class_dir.glob("*.jpg")))

            removed = removal_by_class[(split, class_dir.name)]

            remaining = original - removed

            split_total += remaining

            print(f"{class_dir.name}: "
                  f"{original} - {removed} = {remaining}")

    print(f"Projected split total: {split_total}")




AUDIT_DIR = Path("data/audit")
QUARANTINE_ROOT = Path("data/quarantine/exact_duplicates")

AUDIT_DIR.mkdir(parents=True, exist_ok=True)

manifest_path = AUDIT_DIR / "exact_duplicate_removal_plan.csv"



manifest_rows = []

removal_set = set(removal_candidates)

for file_hash, paths in duplicate_groups.items():

    retained = [path for path in paths
                if path not in removal_set]

    assert len(retained) == 1

    for path in paths:
        if path in removal_set:

            destination = (
                QUARANTINE_ROOT
                / path.relative_to(DATASET_ROOT)
            )

            manifest_rows.append([
                file_hash,
                str(retained[0]),
                str(path),
                str(destination)
            ])



assert len(manifest_rows) == len(removal_candidates)

with manifest_path.open("w", newline="",
                        encoding="utf-8") as file:

    writer = csv.writer(file)

    writer.writerow([
        "sha256",
        "retained_image",
        "source_path",
        "quarantine_path"
    ])

    writer.writerows(manifest_rows)

print("\nManifest records:", len(manifest_rows))
print("Manifest saved to:", manifest_path)