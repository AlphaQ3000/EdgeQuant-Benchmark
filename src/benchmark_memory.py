import os
import sys
import json
import gc
import resource
import subprocess

from pathlib import Path

OUTPUT_DIR = Path("reports/benchmark")

METADATA = Path(
    "data/audit/image_quality_stratified.csv"
)

NUM_THREADS = 1
WARMUP_RUNS = 30
INFERENCE_RUNS = 100
TRIALS = 3
SEED = 42

MEMORY_TARGET_MB = 20

MODELS = {
    "fp32": Path(
        "models/mobilenetv2_food11_fp32.tflite"
    ),
    "random": Path(
        "models/mobilenetv2_food11_int8_corrected.tflite"
    ),
    "class_balanced": Path(
        "models/mobilenetv2_food11_int8_class_balanced.tflite"
    ),
    "quality_stratified": Path(
        "models/mobilenetv2_food11_int8_quality_stratified.tflite"
    )
}



def current_rss_bytes():

    output = subprocess.check_output(
        [
            "/bin/ps",
            "-o", "rss=",
            "-p", str(os.getpid())
        ],
        text=True
    )

    return int(output.strip()) * 1024


def peak_rss_bytes():

    assert sys.platform == "darwin"

    return resource.getrusage(
        resource.RUSAGE_SELF
    ).ru_maxrss


def to_mib(value):

    return value / (1024 ** 2)



def prepare_benchmark_image():

    import numpy as np
    import pandas as pd

    from preprocessing import preprocess_image

    df = pd.read_csv(METADATA)

    validation_df = df[
        df["split"] == "validation"
    ].sort_values("image_path")

    samples = validation_df.sample(
        n=100,
        replace=False,
        random_state=SEED
    )

    path = samples.iloc[0]["image_path"]

    image = preprocess_image(path)

    image = np.expand_dims(image, axis=0)

    assert image.shape == (1, 224, 224, 3)
    assert image.dtype == np.float32

    return image, path



def benchmark_memory(name, trial):

    import numpy as np
    import tensorflow as tf

    image, image_path = prepare_benchmark_image()

    gc.collect()

    baseline_rss = current_rss_bytes()

    baseline_peak = peak_rss_bytes()

    interpreter = tf.lite.Interpreter(
        model_path=str(MODELS[name]),
        num_threads=NUM_THREADS
    )

    interpreter.allocate_tensors()

    allocated_rss = current_rss_bytes()

    input_details = interpreter.get_input_details()[0]

    input_index = input_details["index"]

    if input_details["dtype"] == np.int8:

        scale, zero_point = (
            input_details["quantization"]
        )

        assert scale > 0

        raw = np.rint(
            image.astype(np.float64) / scale
        ) + zero_point

        input_tensor = np.clip(
            raw, -128, 127
        ).astype(np.int8)

        del raw

    else:

        assert input_details["dtype"] == np.float32

        input_tensor = image

    interpreter.set_tensor(
        input_index, input_tensor
    )

    for _ in range(WARMUP_RUNS):

        interpreter.invoke()

    warmed_rss = current_rss_bytes()

    inference_rss = []

    for index in range(INFERENCE_RUNS):

        interpreter.set_tensor(
            input_index, input_tensor
        )

        interpreter.invoke()

        if (index + 1) % 10 == 0:

            inference_rss.append(
                current_rss_bytes()
            )

    final_rss = current_rss_bytes()

    final_peak = peak_rss_bytes()

    maximum_sampled_rss = max(
        allocated_rss,
        warmed_rss,
        final_rss,
        *inference_rss
    )

    incremental_rss = max(
        0, maximum_sampled_rss - baseline_rss
    )

    peak_growth = max(
        0, final_peak - baseline_peak
    )

    result = {
        "model": name,
        "trial": trial,
        "image_path": image_path,
        "baseline_rss_mib": to_mib(baseline_rss),
        "allocated_rss_mib": to_mib(allocated_rss),
        "warmed_rss_mib": to_mib(warmed_rss),
        "final_rss_mib": to_mib(final_rss),
        "maximum_sampled_rss_mib": to_mib(
            maximum_sampled_rss
        ),
        "incremental_rss_mib": to_mib(
            incremental_rss
        ),
        "incremental_rss_mb": (
            incremental_rss / 1_000_000
        ),
        "process_peak_rss_mib": to_mib(final_peak),
        "process_peak_growth_mib": to_mib(
            peak_growth
        )
    }

    output = OUTPUT_DIR / (
        f"{name}_memory_trial_{trial}.json"
    )

    output.write_text(
        json.dumps(result, indent=4)
    )

    print(f"\n--- {name.upper()} Memory Trial {trial} ---")

    print("Baseline RSS (MiB):",
          round(result["baseline_rss_mib"], 4))

    print("Allocated RSS (MiB):",
          round(result["allocated_rss_mib"], 4))

    print("Warmed RSS (MiB):",
          round(result["warmed_rss_mib"], 4))

    print("Incremental RSS (MiB):",
          round(result["incremental_rss_mib"], 4))

    print("Process peak RSS (MiB):",
          round(result["process_peak_rss_mib"], 4))

    print("Report saved to:", output)



def summarize_memory():

    import pandas as pd

    records = []

    for name in MODELS:

        for trial in range(1, TRIALS + 1):

            path = OUTPUT_DIR / (
                f"{name}_memory_trial_{trial}.json"
            )

            records.append(
                json.loads(path.read_text())
            )

    results = pd.DataFrame(records)

    assert len(results) == len(MODELS) * TRIALS

    summary = results.groupby(
        "model", sort=False
    ).agg(
        trials=("trial", "count"),
        baseline_rss_mib=(
            "baseline_rss_mib", "median"
        ),
        incremental_rss_mean_mib=(
            "incremental_rss_mib", "mean"
        ),
        incremental_rss_median_mib=(
            "incremental_rss_mib", "median"
        ),
        incremental_rss_max_mib=(
            "incremental_rss_mib", "max"
        ),
        incremental_rss_max_mb=(
            "incremental_rss_mb", "max"
        ),
        process_peak_rss_mib=(
            "process_peak_rss_mib", "median"
        ),
        process_peak_growth_mib=(
            "process_peak_growth_mib", "median"
        )
    ).reset_index()

    fp32_memory = summary.loc[
        summary["model"] == "fp32",
        "incremental_rss_median_mib"
    ].iloc[0]

    if fp32_memory > 0:

        summary["memory_reduction_pct"] = (
            1 - (
                summary["incremental_rss_median_mib"]
                / fp32_memory
            )
        ) * 100

    else:

        summary["memory_reduction_pct"] = float("nan")

    summary["memory_target_pass"] = (
        summary["incremental_rss_max_mb"]
        <= MEMORY_TARGET_MB
    )

    print("\n--- Comparative Memory Results ---")

    print(
        summary.round(4).to_string(index=False)
    )

    results.to_csv(
        OUTPUT_DIR / "memory_raw.csv",
        index=False
    )

    summary.to_csv(
        OUTPUT_DIR / "memory_summary.csv",
        index=False
    )

    print("\nReports saved to:", OUTPUT_DIR)




def main():

    OUTPUT_DIR.mkdir(
        parents=True, exist_ok=True
    )

    if len(sys.argv) == 3:

        name = sys.argv[1]

        trial = int(sys.argv[2])

        assert name in MODELS

        benchmark_memory(name, trial)

        return

    for trial in range(1, TRIALS + 1):

        for name in MODELS:

            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    name,
                    str(trial)
                ],
                check=True
            )

    summarize_memory()


if __name__ == "__main__":

    main()


