import csv
from pathlib import Path
from collections import Counter

REPORT = Path("data/audit/perceptual_candidates.csv")

with REPORT.open("r", encoding="utf-8", newline="") as file:
    candidates = list(csv.DictReader(file))

confirmed_pairs = [
    row for row in candidates
    if int(row["distance"]) == 0
]

assert len(confirmed_pairs) == 19

groups = []

for pair in confirmed_pairs:

    members = {
        Path(pair["image_a"]),
        Path(pair["image_b"])
    }

    overlapping_groups = [
        group for group in groups
        if group & members
    ]

    for group in overlapping_groups:
        members.update(group)
        groups.remove(group)

    groups.append(members)

print("Confirmed duplicate pairs:", len(confirmed_pairs))
print("Unique duplicate groups:", len(groups))

print("Images involved:",
      sum(len(group) for group in groups))

print("Redundant images:",
      sum(len(group) - 1 for group in groups))

print("Group size distribution:",
      Counter(len(group) for group in groups))



DATASET_ROOT = Path("data/processed/food_11")

split_priority = {
    "evaluation": 0,
    "validation": 1,
    "training": 2
}

removal_candidates = []

for group in groups:

    ordered_paths = sorted(
        group,
        key=lambda path: (
            split_priority[path.relative_to(DATASET_ROOT).parts[0]],
            str(path)
        )
    )

    removal_candidates.extend(ordered_paths[1:])

print("\n--- Proposed Near-Duplicate Removal ---")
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

for split in ["training", "validation", "evaluation"]:
    print(f"{split}: {removal_by_split[split]}")

print("\n--- Proposed Removals by Class ---")

for combination, count in removal_by_class.most_common():
    print(f"{combination}: {count}")




AUDIT_DIR = Path("data/audit")
QUARANTINE_ROOT = Path("data/quarantine/near_duplicates")

AUDIT_DIR.mkdir(parents=True, exist_ok=True)

manifest_path = AUDIT_DIR / "near_duplicate_removal_plan.csv"

manifest_rows = []

removal_set = set(removal_candidates)

for group_id, group in enumerate(groups, start=1):

    retained = [
        path for path in group
        if path not in removal_set
    ]

    assert len(retained) == 1

    for path in sorted(group):

        if path in removal_set:

            destination = (
                QUARANTINE_ROOT
                / path.relative_to(DATASET_ROOT)
            )

            manifest_rows.append([
                group_id,
                str(retained[0]),
                str(path),
                str(destination),
                0,
                "visually_confirmed"
            ])




assert len(manifest_rows) == 19

with manifest_path.open("x", newline="",
                        encoding="utf-8") as file:

    writer = csv.writer(file)

    writer.writerow([
        "group_id",
        "retained_image",
        "source_path",
        "quarantine_path",
        "phash_distance",
        "review_status"
    ])

    writer.writerows(manifest_rows)

print("\nManifest records:", len(manifest_rows))
print("Manifest saved to:", manifest_path)



