import numpy as np
import tensorflow as tf

from pathlib import Path
from collections import Counter
from preprocessing import preprocess_image

MODEL_PATH = Path(
    "models/mobilenetv2_food11_int8_corrected.tflite"
)

interpreter = tf.lite.Interpreter(
    model_path=str(MODEL_PATH),
    num_threads=1,
    experimental_op_resolver_type=(
        tf.lite.experimental.OpResolverType
        .BUILTIN_WITHOUT_DEFAULT_DELEGATES
    )
)

interpreter.allocate_tensors()

input_details = interpreter.get_input_details()[0]
output_details = interpreter.get_output_details()[0]


for name, tensor in [
    ("Input", input_details),
    ("Output", output_details)
]:

    print(f"\n--- {name} Tensor ---")

    print("Name:", tensor["name"])
    print("Shape:", tensor["shape"])
    print("Data type:", tensor["dtype"])
    print("Quantization:", tensor["quantization"])

    scale, zero_point = tensor["quantization"]

    assert tensor["dtype"] == np.int8
    assert scale > 0

    real_min = scale * (-128 - zero_point)
    real_max = scale * (127 - zero_point)

    print("Scale:", scale)
    print("Zero point:", zero_point)
    print("Representable minimum:", real_min)
    print("Representable maximum:", real_max)




tensor_details = interpreter.get_tensor_details()

dtype_counts = Counter(
    np.dtype(tensor["dtype"]).name
    for tensor in tensor_details
)

print("\n--- Internal Tensor Data Types ---")

for dtype, count in dtype_counts.most_common():

    print(f"{dtype}: {count}")

floating_tensors = [
    tensor["name"]
    for tensor in tensor_details
    if np.issubdtype(tensor["dtype"], np.floating)
]

print("\nFloating-point tensors:", len(floating_tensors))

for name in floating_tensors:
    print(name)



import pandas as pd

MANIFEST = Path(
    "data/calibration/diagnostic_samples.csv"
)

calibration_df = pd.read_csv(MANIFEST)

sample_path = calibration_df.iloc[0]["image_path"]

image = preprocess_image(sample_path)

scale, zero_point = input_details["quantization"]

print("\n--- Correctly Preprocessed Input ---")

print("Image:", sample_path)
print("Minimum:", image.min())
print("Maximum:", image.max())
print("Mean:", image.mean())

print("Negative values (%):",
      np.mean(image < 0) * 100)



raw_quantized = np.rint(
    image.astype(np.float64) / scale
) + zero_point

clipping_mask = (
    (raw_quantized < -128)
    | (raw_quantized > 127)
)

print("\n--- Before Clipping ---")

print("Minimum integer value:", raw_quantized.min())
print("Maximum integer value:", raw_quantized.max())

print("Values requiring clipping (%):",
      clipping_mask.mean() * 100)



quantized = np.clip(
    raw_quantized,
    -128,
    127
).astype(np.int8)

reconstructed = scale * (
    quantized.astype(np.float64) - zero_point
)

error = np.abs(image - reconstructed)

print("\n--- Quantization Reconstruction ---")

print("Quantized dtype:", quantized.dtype)

print("Quantized range:",
      quantized.min(), quantized.max())

print("Reconstructed range:",
      reconstructed.min(), reconstructed.max())

print("Reconstruction MAE:", error.mean())

print("Maximum reconstruction error:", error.max())



results = []

for _, record in calibration_df.iterrows():

    image = preprocess_image(
        record["image_path"]
    ).astype(np.float64)

    raw_quantized = np.rint(image / scale) + zero_point

    clipping_mask = (
        (raw_quantized < -128)
        | (raw_quantized > 127)
    )

    quantized = np.clip(
        raw_quantized, -128, 127
    ).astype(np.int8)

    reconstructed = scale * (
        quantized.astype(np.float64) - zero_point
    )

    error = np.abs(image - reconstructed)

    results.append({
        "image_path": record["image_path"],
        "class": record["class"],
        "brightness": record["brightness"],
        "contrast": record["contrast"],
        "quality_stratum": record["quality_stratum"],
        "negative_values_pct": np.mean(image < 0) * 100,
        "clipping_pct": clipping_mask.mean() * 100,
        "reconstruction_mae": error.mean(),
        "maximum_error": error.max()
    })




results_df = pd.DataFrame(results)

assert len(results_df) == 300

print("\n--- Aggregate Clipping Analysis ---")

print(
    results_df[
        ["clipping_pct", "reconstruction_mae"]
    ].describe().round(6)
)

print("\nImages affected by clipping:",
      (results_df["clipping_pct"] > 0).sum())

print("Images with over 50% clipping:",
      (results_df["clipping_pct"] > 50).sum())

if results_df["clipping_pct"].nunique() > 1:

    correlation = results_df["brightness"].corr(
        results_df["clipping_pct"]
    )

    print("Brightness-clipping correlation:",
          correlation)

else:

    print(
        "Brightness-clipping correlation: "
        "Undefined (constant clipping rate)"
    )




stratum_summary = results_df.groupby(
    "quality_stratum"
).agg(
    images=("image_path", "count"),
    mean_clipping_pct=("clipping_pct", "mean"),
    mean_reconstruction_mae=("reconstruction_mae", "mean"),
    max_clipping_pct=("clipping_pct", "max")
)

print("\n--- Clipping by Quality Stratum ---")

print(stratum_summary.round(4).to_string())



OUTPUT = Path(
    "data/audit/corrected_input_diagnostics.csv"
)

results_df.to_csv(OUTPUT, index=False)

print("\nDiagnostic report saved to:", OUTPUT)




