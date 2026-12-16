import sys
import subprocess
import time
import numpy as np
import pandas as pd
import tensorflow as tf

from pathlib import Path
from preprocessing import preprocess_image

OUTPUT_DIR = Path("reports/benchmark")

METADATA = Path(
    "data/audit/image_quality_stratified.csv"
)

SAMPLE_SIZE = 100
WARMUP_RUNS = 30
REPETITIONS = 3
NUM_THREADS = 1
SEED = 42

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


def load_benchmark_paths():

    df = pd.read_csv(METADATA)

    validation_df = df[
        df["split"] == "validation"
    ].sort_values("image_path")

    samples = validation_df.sample(
        n=SAMPLE_SIZE,
        replace=False,
        random_state=SEED
    )

    paths = samples["image_path"].tolist()

    assert len(paths) == SAMPLE_SIZE
    assert len(set(paths)) == SAMPLE_SIZE

    return paths



def prepare_inputs(paths, input_details):

    inputs = []

    for path in paths:

        image = preprocess_image(path)

        image = np.expand_dims(image, axis=0)

        if input_details["dtype"] == np.int8:

            scale, zero_point = (
                input_details["quantization"]
            )

            assert scale > 0

            raw = np.rint(
                image.astype(np.float64) / scale
            ) + zero_point

            image = np.clip(
                raw, -128, 127
            ).astype(np.int8)

        else:

            assert input_details["dtype"] == np.float32

            image = image.astype(np.float32)

        inputs.append(
            np.ascontiguousarray(image)
        )

    return inputs



def benchmark_model(name):

    model_path = MODELS[name]

    assert model_path.is_file()

    interpreter = tf.lite.Interpreter(
        model_path=str(model_path),
        num_threads=NUM_THREADS
    )

    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()[0]

    input_index = input_details["index"]

    paths = load_benchmark_paths()

    inputs = prepare_inputs(
        paths, input_details
    )

    print(f"\n--- {name.upper()} Latency Benchmark ---")

    print("Benchmark images:", len(inputs))
    print("CPU threads:", NUM_THREADS)
    print("Warm-up runs:", WARMUP_RUNS)

    for index in range(WARMUP_RUNS):

        image = inputs[index % len(inputs)]

        interpreter.set_tensor(input_index, image)

        interpreter.invoke()

    print("Warm-up completed.")

    records = []

    for repetition in range(REPETITIONS):

        for index, image in enumerate(inputs):

            interpreter.set_tensor(
                input_index, image
            )

            start = time.perf_counter_ns()

            interpreter.invoke()

            end = time.perf_counter_ns()

            latency_ms = (end - start) / 1_000_000

            records.append({
                "model": name,
                "repetition": repetition + 1,
                "image_path": paths[index],
                "latency_ms": latency_ms
            })

        print(
            f"Repetition {repetition + 1}"
            f"/{REPETITIONS} completed.",
            flush=True
        )

    results = pd.DataFrame(records)

    assert len(results) == (
        SAMPLE_SIZE * REPETITIONS
    )

    assert np.isfinite(
        results["latency_ms"]
    ).all()

    assert (results["latency_ms"] > 0).all()

    results.to_csv(
        OUTPUT_DIR / f"{name}_latency_raw.csv",
        index=False
    )



def summarize_results():

    summary_records = []

    for name in MODELS:

        results = pd.read_csv(
            OUTPUT_DIR / f"{name}_latency_raw.csv"
        )

        values = results["latency_ms"].to_numpy()

        mean_latency = np.mean(values)

        summary_records.append({
            "model": name,
            "timed_runs": len(values),
            "mean_ms": mean_latency,
            "std_ms": np.std(values),
            "min_ms": np.min(values),
            "p50_ms": np.percentile(values, 50),
            "p95_ms": np.percentile(values, 95),
            "p99_ms": np.percentile(values, 99),
            "max_ms": np.max(values),
            "inference_throughput_ips": (
                1000 / mean_latency
            )
        })

    summary = pd.DataFrame(summary_records)

    fp32_mean = summary.loc[
        summary["model"] == "fp32",
        "mean_ms"
    ].iloc[0]

    summary["speedup_vs_fp32"] = (
        fp32_mean / summary["mean_ms"]
    )

    summary["latency_reduction_pct"] = (
        1 - summary["mean_ms"] / fp32_mean
    ) * 100

    summary["p95_target_pass"] = (
        summary["p95_ms"] <= 25
    )

    print("\n--- Comparative Latency Results ---")

    print(
        summary.round(4).to_string(index=False)
    )

    summary.to_csv(
        OUTPUT_DIR / "latency_summary.csv",
        index=False
    )

    print("\nReports saved to:", OUTPUT_DIR)



def main():

    OUTPUT_DIR.mkdir(
        parents=True, exist_ok=True
    )

    if len(sys.argv) == 2:

        name = sys.argv[1]

        assert name in MODELS

        benchmark_model(name)

        return

    for name in MODELS:

        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                name
            ],
            check=True
        )

    summarize_results()


if __name__ == "__main__":

    main()



