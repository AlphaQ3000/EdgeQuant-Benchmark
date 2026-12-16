import numpy as np
import tensorflow as tf
import time

from pathlib import Path
from dataset_pipeline import create_dataset, df

MODEL_PATH = Path("mobilenet_v2_fp32.keras")

FEATURE_DIR = Path("data/features")
FEATURE_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_DIM = 1280


original_model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

backbone = tf.keras.Model(
    inputs=original_model.input,
    outputs=original_model.layers[-2].output,
    name="mobilenetv2_backbone"
)

backbone.trainable = False

print("Backbone output:", backbone.output_shape)
print("Backbone parameters:", backbone.count_params())



def extract_features(split):

    dataset = create_dataset(
        split,
        shuffle_training=False
    )

    split_df = df[df["split"] == split]

    image_count = len(split_df)

    features = np.empty(
        (image_count, FEATURE_DIM),
        dtype=np.float32
    )

    labels = np.empty(
        image_count,
        dtype=np.int32
    )

    processed = 0

    start_time = time.perf_counter()

    print(f"\nExtracting features: {split}")

    for batch_index, (images, batch_labels) in enumerate(dataset):

        batch_features = backbone(
            images,
            training=False
        ).numpy()

        batch_size = len(batch_features)

        end_index = processed + batch_size

        features[processed:end_index] = batch_features

        labels[processed:end_index] = batch_labels.numpy()

        processed = end_index

        if (batch_index + 1) % 50 == 0:
            print(f"Processed: {processed}/{image_count}")

    elapsed_time = time.perf_counter() - start_time

    assert processed == image_count
    assert np.isfinite(features).all()

    assert np.array_equal(
        labels,
        split_df["label"].to_numpy()
    )

    return features, labels, elapsed_time



if __name__ == "__main__":

    for split in ["training", "validation"]:

        features, labels, elapsed = extract_features(split)

        output_path = FEATURE_DIR / f"{split}_features.npz"

        paths = df.loc[
            df["split"] == split,
            "image_path"
        ].to_numpy(dtype=str)

        np.savez(
            output_path,
            features=features,
            labels=labels,
            image_paths=paths
        )

        print(f"\n--- {split.title()} Feature Summary ---")

        print("Feature shape:", features.shape)
        print("Feature dtype:", features.dtype)
        print("Label shape:", labels.shape)
        print("Minimum feature value:", features.min())
        print("Maximum feature value:", features.max())
        print("Mean feature value:", features.mean())
        print("Extraction time (seconds):", round(elapsed, 2))

        print("Images per second:",
              round(len(features) / elapsed, 2))

        print("Saved to:", output_path)



