import numpy as np
import pandas as pd

from pathlib import Path

METADATA_PATH = Path(
    "data/audit/image_quality_stratified.csv"
)

CALIBRATION_DIR = Path("data/calibration")

CALIBRATION_SIZE = 300
SEED = 42

CALIBRATION_DIR.mkdir(
    parents=True, exist_ok=True
)

df = pd.read_csv(METADATA_PATH)

training_df = df[
    df["split"] == "training"
].sort_values("image_path").reset_index(drop=True)

assert len(training_df) == 9540
assert training_df["image_path"].is_unique


def random_sampling():

    samples = training_df.sample(
        n=CALIBRATION_SIZE,
        replace=False,
        random_state=SEED
    ).reset_index(drop=True)

    return samples



def balanced_sampling(group_column):

    rng = np.random.default_rng(SEED)

    groups = sorted(
        training_df[group_column].unique()
    )

    number_of_groups = len(groups)

    base_count, remainder = divmod(
        CALIBRATION_SIZE,
        number_of_groups
    )

    extra_groups = set(
        rng.choice(
            groups,
            size=remainder,
            replace=False
        )
    )

    selected_groups = []

    for group in groups:

        group_df = training_df[
            training_df[group_column] == group
        ]

        sample_count = base_count + int(
            group in extra_groups
        )

        assert len(group_df) >= sample_count

        samples = group_df.sample(
            n=sample_count,
            replace=False,
            random_state=int(
                rng.integers(0, 2**32 - 1)
            )
        )

        selected_groups.append(samples)

    combined = pd.concat(
        selected_groups,
        ignore_index=True
    )

    combined = combined.sample(
        frac=1,
        random_state=SEED
    ).reset_index(drop=True)

    return combined



def class_balanced_sampling():

    return balanced_sampling("class")


def quality_stratified_sampling():

    return balanced_sampling("quality_stratum")


def validate_samples(samples, strategy):

    assert len(samples) == CALIBRATION_SIZE

    assert samples["image_path"].is_unique

    assert samples["split"].eq("training").all()

    assert samples["image_path"].apply(
        lambda path: Path(path).is_file()
    ).all()

    if strategy == "class_balanced":

        counts = samples["class"].value_counts()

        assert len(counts) == 11
        assert counts.min() == 27
        assert counts.max() == 28

    elif strategy == "quality_stratified":

        counts = samples[
            "quality_stratum"
        ].value_counts()

        assert len(counts) == 9
        assert counts.min() == 33
        assert counts.max() == 34

    print("All validation checks passed.")




def report_distribution(samples):

    print("\nClass distribution:")

    print(
        samples["class"]
        .value_counts()
        .sort_index()
    )

    print("\nQuality-stratum distribution:")

    print(
        samples["quality_stratum"]
        .value_counts()
        .sort_index()
    )

    print("\nImage quality statistics:")

    print(
        samples[["brightness", "contrast"]]
        .describe()
        .round(2)
    )



def main():

    strategies = {
        "random": random_sampling,
        "class_balanced": class_balanced_sampling,
        "quality_stratified": quality_stratified_sampling
    }

    for strategy, sampling_function in strategies.items():

        print(f"\n--- {strategy.upper()} ---")

        samples = sampling_function()

        validate_samples(samples, strategy)

        if strategy == "random":

            diagnostic_df = pd.read_csv(
                CALIBRATION_DIR
                / "diagnostic_samples.csv"
            )

            assert (
                samples["image_path"].tolist()
                == diagnostic_df["image_path"].tolist()
            )

            print(
                "Random manifest matches "
                "original diagnostic manifest."
            )

        report_distribution(samples)

        output = (
            CALIBRATION_DIR / f"{strategy}_samples.csv"
        )

        samples.to_csv(output, index=False)

        print("\nManifest saved to:", output)


if __name__ == "__main__":

    main()


