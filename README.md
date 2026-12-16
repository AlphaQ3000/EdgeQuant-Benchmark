# EdgeQuant Benchmark

**Edge ML optimization, numerical debugging and post-training INT8 quantization of MobileNetV2 for CPU deployment.**

EdgeQuant Benchmark investigates how calibration preprocessing and representative dataset composition affect the accuracy, robustness and resource requirements of a quantized neural network. The project covers the complete experimental pipeline, from dataset quality auditing and transfer learning to numerical diagnostics, calibration strategy comparison and CPU inference profiling.

## Key results

- **85.19%** evaluation accuracy for the corrected random-calibration INT8 model, compared with **85.10%** for FP32.
- **69.45%** reduction in serialized TensorFlow Lite model size, from 8.51 MiB to 2.60 MiB.
- **48.80%** reduction in median incremental resident memory (RSS) for the random-calibration model.
- **29.06 percentage points** of validation accuracy recovered by correcting a controlled calibration-preprocessing defect.
- All three correctly calibrated INT8 variants met the predefined deployment constraints.

## Experimental workflow

1. **Dataset auditing:** Exact-file, decoded-pixel and perceptual duplicate checks to reduce cross-split contamination. Brightness and RMS contrast were used to construct nine image-quality strata from training-derived tertiles.
2. **FP32 baseline:** Adapted an ImageNet-pretrained MobileNetV2 backbone to Food-11 with a lightweight softmax classification head. Verified Keras-to-TFLite prediction parity on the validation split.
3. **Controlled defect diagnosis:** Introduced a calibration normalization mismatch and investigated input quantization ranges, clipping, reconstruction error and intermediate activation responses.
4. **Correction:** Reused the inference preprocessing pipeline for calibration and validated input shape, dtype, finite values and numerical range.
5. **Calibration comparison:** Compared random, class-balanced and image-quality-stratified sampling with 300 unique training images per strategy, keeping the source model and quantization configuration fixed.
6. **Deployment benchmarking:** Compared overall accuracy, worst-slice degradation, CPU inference latency, incremental RSS and serialized model size against predefined resource constraints.

## Calibration defect: numerical diagnosis

MobileNetV2 expects normalized inputs in approximately `[-1, 1]` (`x / 127.5 - 1`). The controlled defective calibration pipeline instead used `x / 255`, producing inputs in `[0, 1]` while inference retained the correct normalization. The resulting input quantization range could not represent negative normalized values, causing destructive clipping.

| Metric | Defective INT8 | Corrected INT8 |
|---|---:|---:|
| Validation accuracy | 52.94% | 82.00% |
| Mean input clipping | 55.80% | 0.00% |
| Input reconstruction MAE | 0.304366 | 0.003922 |

The FP32 validation accuracy was 83.00%. The correction recovered approximately 96.68% of the accuracy lost to the controlled defect. Intermediate activation probes examined how input distortion affected FP32 feature representations; they did not measure internal INT8 operator errors directly.

## Comparative benchmark

Evaluation: 3,343 reserved Food-11 images. Lower latency, memory and worst-slice loss are preferable.

| Metric | FP32 | INT8 random | INT8 class-balanced | INT8 quality-stratified |
|---|---:|---:|---:|---:|
| Overall accuracy (%) | 85.1032 | 85.1929 | 84.8639 | 85.1630 |
| Worst quality-slice loss (pp) | — | 1.4045 | 2.0173 | 1.4409 |
| Mean latency (ms) | 9.8593 | 10.9331 | 10.8780 | 11.9383 |
| p95 latency (ms) | 14.5874 | 11.6308 | 11.5097 | 17.6573 |
| Median incremental RSS (MiB) | 23.1719 | 11.8633 | 11.9375 | 11.8203 |
| Maximum incremental RSS (MB) | 24.3589 | 12.5665 | 12.5829 | 12.5051 |
| Model size (MiB) | 8.5109 | 2.6003 | 2.6003 | 2.6003 |

Deployment targets: overall accuracy loss ≤ 2 percentage points; worst quality-slice loss ≤ 4 percentage points; p95 latency ≤ 25 ms; maximum incremental RSS ≤ 20 MB.

Random calibration is a practical candidate because it meets all four gates with a simple sampling procedure and competitive accuracy. The small observed accuracy differences do not establish statistical superiority. INT8 reduced memory and storage, but did not improve mean latency on the tested CPU.

## Dataset and model

| Property | Value |
|---|---|
| Dataset | Food-11 |
| Retained images | 15,994 |
| Training / validation / evaluation | 9,540 / 3,111 / 3,343 |
| Classes | 11 |
| Input | 224 × 224 × 3 |
| Architecture | MobileNetV2, frozen backbone and trained classifier head |
| Parameters | 2,272,075 total; 14,091 trainable |
| Calibration | 300 images per strategy; seed 42 |

## Repository guide

| Component | Purpose |
|---|---|
| `src/` | Dataset auditing, baseline training, quantization, diagnostics and benchmarking scripts |
| `reports/final/research_report.md` | Detailed research methodology and findings |
| `reports/final/consolidated_model_comparison.csv` | Consolidated benchmark results |
| `reports/final/defect_correction_summary.csv` | Defect correction results |
| `reports/evaluation/` | Aggregate accuracy and quality-slice metrics |
| `reports/benchmark/` | Latency and memory summaries |
| `requirements.txt` | Pinned experimental dependencies |
| `verify_environment.py` | Environment verification utility |

Key implementation modules: `preprocessing.py`, `calibration_sampling.py`, `quantize_defective.py`, `quantize_corrected.py`, `analyze_activations.py`, `quantize_strategies.py`, `evaluate_strategies.py`, `benchmark_latency.py`, `benchmark_memory.py`, and `consolidate_results.py`.

## Environment and reproduction

The experiments were conducted on macOS 15.4.1, Intel Core i5-10500 (3.10 GHz), 8 GB RAM, Python 3.11.9 and TensorFlow 2.16.2, using CPU-only TensorFlow Lite inference with one thread and batch size 1.

To set up the pinned software environment with a compatible Python 3.11 interpreter:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The dataset, generated manifests, model checkpoints, exported models and intermediate artifacts are intentionally excluded. A fresh clone is therefore not a turnkey reproduction. Full experiments require obtaining an appropriately licensed Food-11 dataset, recreating the expected data layout and audit manifests, and rebuilding the baseline and quantized models. Refer to the individual scripts and research report for the experimental stages and prerequisites. Review dataset quarantine scripts before running them, as they modify local dataset organization.

## Limitations

- Results are specific to one architecture, dataset, calibration seed and CPU configuration.
- Brightness and contrast strata are proxies for image quality, not comprehensive robustness tests.
- Fixed benchmark ordering and uncontrolled system activity limit latency comparisons. Sampled incremental RSS is not an exact measurement of tensor-arena memory.
- Duplicate auditing reduces identified contamination but cannot guarantee its complete absence.
- The reserved evaluation split was used to compare candidates; there is no independent post-selection test.

Dataset images and model weights are not redistributed in this repository.
