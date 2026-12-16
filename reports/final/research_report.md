# Post-Training INT8 Quantization of MobileNetV2 for Resource-Constrained CPU Inference

## 1. Executive Summary

This study investigates the numerical reliability and deployment performance of full-integer post-training quantization (PTQ) of MobileNetV2 for food image classification.

The investigation consisted of two primary objectives:

- Diagnose and correct a controlled calibration-preprocessing defect.
- Compare random, class-balanced and image-quality-stratified representative calibration sampling strategies under identical quantization and evaluation conditions.

Correcting the calibration defect eliminated observed destructive input clipping and recovered 96.68% of the classification accuracy lost due to the defect.

All three correctly calibrated INT8 models satisfied the predefined accuracy, quality-slice, latency and incremental memory targets. Quantization reduced model storage by 69.45% and median incremental resident memory consumption by approximately 49%, although average inference latency increased on the tested CPU.

## 2. Research Objectives

1. Investigate the numerical consequences of calibration-preprocessing inconsistencies.
2. Analyze intermediate activation responses to altered input distributions.
3. Validate a corrected full-integer INT8 quantization pipeline.
4. Investigate the effects of representative calibration dataset composition.
5. Evaluate classification accuracy, quality-slice reliability, CPU inference latency and runtime memory consumption.

## 3. Experimental Environment

| Component | Configuration |
|---|---|
| Processor | Intel Core i5-10500 @ 3.10 GHz |
| System memory | 8 GB |
| Operating system | macOS 15.4.1 |
| Python | 3.11.9 |
| TensorFlow | 2.16.2 |
| Inference runtime | TensorFlow Lite |
| Inference threads | 1 |
| Inference batch size | 1 |
| Random seed | 42 |
| Hardware acceleration | CPU |

## 4. Dataset Preparation

The Food-11 image dataset was subjected to exact-file, decoded-pixel and perceptual duplicate auditing to reduce potential cross-split contamination.

| Dataset split | Original images | Retained images |
|---|---:|---:|
| Training | 9,866 | 9,540 |
| Validation | 3,430 | 3,111 |
| Evaluation | 3,347 | 3,343 |
| Total | 16,643 | 15,994 |

A total of 649 redundant images were quarantined. The duplicate audit reduces identified contamination but does not guarantee the absence of all possible near-duplicates.

Image brightness and RMS contrast were calculated using grayscale intensity statistics. Training-derived tertile thresholds were used to construct nine brightness–contrast quality strata.

Spatial preprocessing consisted of EXIF orientation correction, RGB conversion, aspect-ratio-preserving center cropping and bilinear resizing to 224 × 224 pixels.

MobileNetV2-compatible normalization mapped input intensities to approximately [−1, 1].

## 5. FP32 Reference Model

An ImageNet-pretrained MobileNetV2 backbone was adapted to the 11-class Food-11 classification problem.

The backbone was frozen, and a lightweight softmax classifier was trained using precomputed feature representations.

| Property | Value |
|---|---:|
| Total parameters | 2,272,075 |
| Trainable parameters | 14,091 |
| Feature dimensions | 1,280 |
| Validation accuracy | 82.9958% |
| Evaluation accuracy | 85.1032% |
| FP32 TFLite model size | 8.5109 MiB |

The FP32 TensorFlow Lite reference was validated against the Keras model before quantization. No classification disagreements were observed across the 3,111 validation images.

## 6. Controlled Calibration Defect Investigation

### 6.1 Defect specification

A controlled numerical preprocessing defect was deliberately introduced into the representative calibration pipeline.

Correct normalization:

x' = x / 127.5 − 1

Defective normalization:

x' = x / 255

The defect changed calibration inputs from [−1, 1] to [0, 1], while inference continued using the correct preprocessing.

The source model, calibration images, sample ordering, spatial preprocessing and quantization configuration were held constant.

### 6.2 Numerical diagnosis

The defective model's input quantization scale was 0.003921569, with a zero point of −128. Consequently, negative normalized input values could not be represented.

Across 300 diagnostic images:

- Mean input clipping was 55.801649%.
- All 300 images experienced clipping.
- 195 images experienced clipping exceeding 50%.
- Mean input reconstruction MAE was 0.304366.
- Brightness and clipping exhibited a Pearson correlation of −0.937192.

The Dark_Low quality stratum experienced the highest mean clipping rate of 78.4298%.

### 6.3 Intermediate activation analysis

Five layers were inspected under three input conditions: correct preprocessing, defective calibration preprocessing and reconstructed inputs obtained through simulated INT8 input quantization.

The analysis consisted of 900 FP32 forward passes, producing 4,500 activation statistics records and 3,000 paired activation error records.

| Layer | Defective input NRMSE | Reconstructed input NRMSE |
|---|---:|---:|
| Conv1 | 1.005760 | 0.755503 |
| Conv1_relu | 0.275328 | 0.205448 |
| block_6_expand_relu | 0.313890 | 0.539221 |
| out_relu | 0.726947 | 1.081113 |
| global_average_pooling2d | 0.532995 | 0.867809 |

The results demonstrated substantial downstream feature distortion associated with altered input distributions.

This experiment measured FP32 activation responses to numerical input changes rather than actual internal INT8 operator errors.

### 6.4 Defect correction

The calibration pipeline was corrected by reusing the validated preprocessing implementation and introducing checks for input shape, numerical range, data type and finite values.

| Metric | Defective INT8 | Corrected INT8 |
|---|---:|---:|
| Validation accuracy | 52.941176% | 81.999357% |
| Accuracy loss | 30.054645 pp | 0.996464 pp |
| Mean input clipping | 55.801649% | 0.000000% |
| Input reconstruction MAE | 0.304366 | 0.003922 |
| Model size | 2.6003 MiB | 2.6003 MiB |

The correction recovered 29.0582 percentage points of validation accuracy, corresponding to 96.6845% of the original accuracy loss.

No destructive input clipping was observed after correction across the diagnostic sample.

## 7. Representative Calibration Sampling Strategies

Three representative calibration strategies were evaluated using 300 unique training images per strategy.

| Strategy | Allocation principle |
|---|---|
| Random | Random sampling without replacement |
| Class-balanced | 27–28 images per food class |
| Quality-stratified | 33–34 images per brightness–contrast stratum |

All strategies used identical source weights, preprocessing and full-integer quantization configurations.

The corrected random-sampling model was reused after verifying that its calibration manifest matched the original diagnostic manifest.

## 8. Final Comparative Evaluation

All four models were evaluated on the reserved dataset of 3,343 images using shared preprocessing and model-specific quantization parameters.

### 8.1 Classification performance

| Metric | FP32 | Random | Class-balanced | Quality-stratified |
|---|---:|---:|---:|---:|
| Overall accuracy (%) | 85.1032 | 85.1929 | 84.8639 | 85.1630 |
| Macro class accuracy (%) | 84.8878 | 85.2862 | 85.2295 | 85.3694 |
| Accuracy loss (pp) | 0.0000 | −0.0897 | 0.2393 | −0.0598 |
| Prediction agreement (%) | 100.0000 | 95.0344 | 94.5259 | 94.7054 |
| Worst quality-slice loss (pp) | — | 1.4045 | 2.0173 | 1.4409 |

Random sampling achieved the highest observed overall accuracy, whereas quality-stratified sampling achieved the highest macro class accuracy.

The difference between the highest and lowest INT8 classification accuracy was approximately 0.329 percentage points, representing only 11 correct classifications.

The observed differences do not establish statistical superiority of any calibration strategy.

### 8.2 CPU inference latency

Inference latency was measured using 100 fixed validation images, 30 warm-up executions and three measurement repetitions per model. Model benchmarking was performed in isolated processes.

| Metric | FP32 | Random | Class-balanced | Quality-stratified |
|---|---:|---:|---:|---:|
| Mean latency (ms) | 9.8593 | 10.9331 | 10.8780 | 11.9383 |
| Median latency (ms) | 8.2675 | 10.7941 | 10.7789 | 11.1161 |
| p95 latency (ms) | 14.5874 | 11.6308 | 11.5097 | 17.6573 |
| p99 latency (ms) | 35.0788 | 12.5834 | 11.9047 | 19.5809 |

INT8 quantization did not improve mean inference latency under the tested CPU runtime configuration.

Random and class-balanced models exhibited lower observed tail latency than FP32. However, fixed benchmark ordering and uncontrolled system activity limit causal interpretation.

### 8.3 Runtime memory consumption

Memory was measured using operating-system-level resident set size measurements across three independent process trials per model.

| Metric | FP32 | Random | Class-balanced | Quality-stratified |
|---|---:|---:|---:|---:|
| Median incremental RSS (MiB) | 23.1719 | 11.8633 | 11.9375 | 11.8203 |
| Maximum incremental RSS (MB) | 24.3589 | 12.5665 | 12.5829 | 12.5051 |
| Incremental memory reduction (%) | — | 48.8031 | 48.4828 | 48.9885 |
| Model size (MiB) | 8.5109 | 2.6003 | 2.6003 | 2.6003 |

All three quantized models achieved approximately 49% lower median incremental RSS and 69.45% lower model storage.

The complete Python and TensorFlow process still consumed substantially more memory than the model-specific incremental RSS.

## 9. Deployment Acceptance Assessment

| Acceptance criterion | Target | Random | Class-balanced | Quality-stratified |
|---|---|---|---|---|
| Overall accuracy loss | ≤ 2 pp | PASS | PASS | PASS |
| Worst quality-slice loss | ≤ 4 pp | PASS | PASS | PASS |
| p95 inference latency | ≤ 25 ms | PASS | PASS | PASS |
| Maximum incremental RSS | ≤ 20 MB | PASS | PASS | PASS |

All three correctly calibrated INT8 models satisfied every predefined quantitative acceptance criterion.

## 10. Engineering Decisions

1. Preserve image aspect ratio through center cropping rather than geometric distortion or artificial padding.
2. Use lazy, memory-efficient dataset preprocessing.
3. Retain a frozen pretrained backbone and train a lightweight classification head.
4. Cache deterministic backbone features to avoid redundant computation.
5. Retain the validated baseline rather than introduce unnecessary fine-tuning.
6. Use FP32 TensorFlow Lite as the runtime-controlled reference.
7. Maintain a fixed representative calibration budget.
8. Perform targeted, memory-efficient intermediate activation analysis.
9. Use full-integer post-training quantization.
10. Introduce a third reconstructed-input condition to distinguish calibration mismatch from input clipping.
11. Unify calibration and inference preprocessing.
12. Allocate balanced sampling remainders reproducibly.
13. Generalize grouped sampling into a reusable implementation.
14. Use a unified quantization pipeline with structural verification.
15. Evaluate models using paired holdout inference.
16. Measure warmed-up inference latency in isolated processes.
17. Use baseline-adjusted, operating-system-level memory measurements.

## 11. Research Limitations

- Only one source architecture and CPU environment were investigated.
- Each calibration strategy used one random seed and one sample budget.
- Brightness and global contrast are limited proxies for image quality.
- Intermediate activation experiments simulated input distortion using FP32 computation.
- Internal INT8 operator errors and delegate coverage were not independently profiled.
- Latency benchmarking may be influenced by thermal conditions, system activity and fixed execution ordering.
- Sampled RSS measurements may miss short-lived memory allocations.
- Observed accuracy differences between correctly calibrated models have not been established as statistically significant.
- Dataset licensing and original image redistribution rights require independent confirmation before external distribution.
- A further independent dataset would be required to obtain an unbiased post-selection performance estimate.

## 12. Conclusion

The investigation demonstrates that calibration-preprocessing consistency is essential for reliable full-integer post-training quantization.

The controlled preprocessing defect caused severe numerical clipping, substantial intermediate feature distortion and a 30.05 percentage-point reduction in validation accuracy. Correcting the defect recovered most of the lost accuracy without increasing model storage.

All three correctly calibrated sampling strategies preserved classification performance while substantially reducing model storage and incremental runtime memory.

Random calibration provides a reasonable provisional deployment candidate due to its simplicity and observed classification performance. However, the differences between the three strategies are insufficient to establish a definitive winner.

The results also demonstrate that model compression and memory savings do not necessarily translate into faster CPU inference.

## 13. Supporting Research Artifacts

- data/calibration/random_samples.csv
- data/calibration/class_balanced_samples.csv
- data/calibration/quality_stratified_samples.csv
- data/audit/defective_input_diagnostics.csv
- data/audit/corrected_input_diagnostics.csv
- data/audit/activation_statistics_summary.csv
- data/audit/activation_error_summary.csv
- reports/evaluation/comparative_predictions.csv
- reports/evaluation/overall_accuracy.csv
- reports/evaluation/quality_slice_accuracy.csv
- reports/evaluation/class_accuracy.csv
- reports/benchmark/latency_summary.csv
- reports/benchmark/memory_summary.csv
- reports/final/consolidated_model_comparison.csv
- reports/final/defect_correction_summary.csv
