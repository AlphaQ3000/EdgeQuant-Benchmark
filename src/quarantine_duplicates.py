import csv
import hashlib
import shutil
from pathlib import Path

MANIFEST = Path("data/audit/exact_duplicate_removal_plan.csv")


DATASET_ROOT = Path("data/processed/food_11").resolve()

QUARANTINE_ROOT = Path(
    "data/quarantine/exact_duplicates"
).resolve()


def calculate_hash(image_path):
    return hashlib.sha256(image_path.read_bytes()).hexdigest()

with MANIFEST.open("r", encoding="utf-8", newline="") as file:
    reader = csv.DictReader(file)
    records = list(reader)

print("Manifest records:", len(records))

print("\nFirst record:")

for key, value in records[0].items():
    print(f"{key}: {value}")


validation_errors = []

for record in records:

    source = Path(record["source_path"])
    retained = Path(record["retained_image"])
    destination = Path(record["quarantine_path"])

    expected_hash = record["sha256"]

    if not source.is_file():
        validation_errors.append(f"Missing source: {source}")
        continue

    if not retained.is_file():
        validation_errors.append(f"Missing retained image: {retained}")
        continue

    if calculate_hash(source) != expected_hash:
        validation_errors.append(f"Source hash mismatch: {source}")

    if calculate_hash(retained) != expected_hash:
        validation_errors.append(f"Retained hash mismatch: {retained}")

    if destination.exists():
        validation_errors.append(f"Destination already exists: {destination}")


print("\n--- Manifest Validation ---")
print("Records checked:", len(records))
print("Validation errors:", len(validation_errors))

if validation_errors:
    for error in validation_errors:
        print(error)
else:
    print("All manifest records passed validation.")



source_paths = []
retained_paths = []
destination_paths = []

for record in records:

    source = Path(record["source_path"]).resolve()
    retained = Path(record["retained_image"]).resolve()
    destination = Path(record["quarantine_path"]).resolve()

    source_paths.append(source)
    retained_paths.append(retained)
    destination_paths.append(destination)

    if not source.is_relative_to(DATASET_ROOT):
        validation_errors.append(f"Invalid source path: {source}")

    if not retained.is_relative_to(DATASET_ROOT):
        validation_errors.append(f"Invalid retained path: {retained}")

    if not destination.is_relative_to(QUARANTINE_ROOT):
        validation_errors.append(f"Invalid destination: {destination}")



if len(source_paths) != len(set(source_paths)):
    validation_errors.append("Repeated source paths detected")

if len(destination_paths) != len(set(destination_paths)):
    validation_errors.append("Repeated destination paths detected")

conflicting_paths = set(source_paths) & set(retained_paths)

if conflicting_paths:
    validation_errors.append(
        "Some retained images are scheduled for removal"
    )


print("\n--- Final Safety Validation ---")
print("Unique source paths:", len(set(source_paths)))
print("Unique destinations:", len(set(destination_paths)))
print("Conflicting paths:", len(conflicting_paths))
print("Total validation errors:", len(validation_errors))

if validation_errors:
    for error in validation_errors:
        print(error)
else:
    print("Removal plan passed all safety checks.")




if validation_errors:
    raise RuntimeError("Quarantine aborted: validation failed.")

if len(records) != 623:
    raise RuntimeError("Unexpected number of manifest records.")

moved_count = 0

for record in records:

    source = Path(record["source_path"])
    destination = Path(record["quarantine_path"])

    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists():
        raise FileExistsError(destination)

    shutil.move(str(source), str(destination))

    moved_count += 1

print("\n--- Quarantine Summary ---")
print("Files successfully moved:", moved_count)
