import json
import numpy as np
import pandas as pd
import tensorflow as tf

from pathlib import Path
from preprocessing import preprocess_image

METADATA_PATH = Path(
    "data/audit/image_quality_stratified.csv"
)

df = pd.read_csv(METADATA_PATH)

classes = sorted(
    df.loc[df["split"] == "training", "class"].unique()
)

class_to_index = {
    class_name: index
    for index, class_name in enumerate(classes)
}

NUM_CLASSES = len(classes)

df["label"] = df["class"].map(class_to_index)

assert NUM_CLASSES == 11
assert df["label"].notna().all()

df["label"] = df["label"].astype(np.int32)

LABEL_MAP_PATH = Path("data/audit/class_mapping.json")


def save_class_mapping():

    with LABEL_MAP_PATH.open("w", encoding="utf-8") as file:
        json.dump(class_to_index, file, indent=4)

    print("Class mapping saved to:", LABEL_MAP_PATH)

if __name__ == "__main__":

    save_class_mapping()


IMAGE_SHAPE = (224, 224, 3)
BATCH_SIZE = 16
SEED = 42


def load_and_preprocess(path):

    file_path = path.decode("utf-8")

    return preprocess_image(file_path)


def tensorflow_preprocess(path, label):

    image = tf.numpy_function(
        func=load_and_preprocess,
        inp=[path],
        Tout=tf.float32
    )

    image.set_shape(IMAGE_SHAPE)

    return image, label




def create_dataset(
    split,
    batch_size=BATCH_SIZE,
    shuffle_training=True
):

    split_df = df[df["split"] == split]

    paths = split_df["image_path"].tolist()

    labels = split_df["label"].to_numpy(
        dtype=np.int32
    )

    dataset = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
    )

    if split == "training" and shuffle_training:

        dataset = dataset.shuffle(
            buffer_size=len(paths),
            seed=SEED,
            reshuffle_each_iteration=True
        )

    dataset = dataset.map(
        tensorflow_preprocess,
        num_parallel_calls=2
    )

    dataset = dataset.batch(
        batch_size,
        drop_remainder=False
    )

    dataset = dataset.prefetch(1)

    return dataset


if __name__ == "__main__":

    training_dataset = create_dataset("training")

    print("\n--- Training Batch Verification ---")


    for images, labels in training_dataset.take(1):

        print("Image batch shape:", images.shape)
        print("Image dtype:", images.dtype)

        print("Minimum:", tf.reduce_min(images).numpy())
        print("Maximum:", tf.reduce_max(images).numpy())

        print("Label batch shape:", labels.shape)
        print("Label dtype:", labels.dtype)
        print("Labels:", labels.numpy())

        print("All values finite:",
              tf.reduce_all(
                  tf.math.is_finite(images)
              ).numpy())



    print("\n--- Dataset Cardinality Verification ---")

    for split in ["training", "validation", "evaluation"]:

        dataset = create_dataset(split)

        image_count = len(df[df["split"] == split])

        expected_batches = (
            image_count + BATCH_SIZE - 1
        ) // BATCH_SIZE

        actual_batches = int(
            dataset.cardinality().numpy()
        )

        print(f"\nSplit: {split}")
        print("Images:", image_count)
        print("Expected batches:", expected_batches)
        print("Actual batches:", actual_batches)

        assert actual_batches == expected_batches

    print("\nAll cardinality checks passed.")