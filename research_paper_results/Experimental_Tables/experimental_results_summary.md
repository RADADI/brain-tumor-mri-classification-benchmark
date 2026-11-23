# Experimental results

**PROVISIONAL: Original experiments, not leakage-corrected.**

## Eight-model benchmark

Values are mean ± sample standard deviation in percentage points across the original seeds 42, 123, and 2026. Each seed's metrics were computed individually. Macro precision, recall, and F1 are unweighted means of the four class metrics. Macro AUC is the unweighted mean of one-vs-rest ROC AUC from each class's saved probabilities, with tied scores given average ranks. Each run covers the same 1,600 test images, 400 per class. Seed variation describes the original runs on this shared test set.

| Architecture | Seeds | Accuracy (%) | Macro precision (%) | Macro recall (%) | Macro F1 (%) | Macro AUC (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ResNet50 | 3 | 89.48 ± 0.16 | 90.38 ± 0.20 | 89.48 ± 0.16 | 89.17 ± 0.16 | 98.01 ± 0.07 |
| InceptionV3 | 3 | 89.23 ± 0.91 | 90.42 ± 0.66 | 89.23 ± 0.91 | 89.00 ± 0.95 | 98.05 ± 0.11 |
| EfficientNetB0 | 3 | 88.15 ± 0.29 | 89.46 ± 0.26 | 88.15 ± 0.29 | 87.73 ± 0.26 | 97.28 ± 0.20 |
| DenseNet121 | 3 | 86.10 ± 1.20 | 87.39 ± 0.96 | 86.10 ± 1.20 | 85.64 ± 1.34 | 97.34 ± 0.20 |
| VGG16 | 3 | 92.21 ± 0.65 | 92.76 ± 0.58 | 92.21 ± 0.65 | 92.02 ± 0.66 | 98.59 ± 0.11 |
| VGG19 | 3 | 90.90 ± 0.69 | 91.17 ± 0.57 | 90.90 ± 0.69 | 90.69 ± 0.69 | 98.32 ± 0.09 |
| ConvNeXt-Tiny | 3 | 92.38 ± 0.47 | 93.07 ± 0.47 | 92.38 ± 0.47 | 92.11 ± 0.49 | 98.43 ± 0.04 |
| Swin-Tiny | 3 | 91.73 ± 0.22 | 92.48 ± 0.37 | 91.73 ± 0.22 | 91.53 ± 0.24 | 98.23 ± 0.10 |

[Benchmark CSV](eight_model_benchmark.csv)

## Per-class performance

Mean ± sample standard deviation in percentage points across the same three seeds. Test support is 400 images per class per seed. The calculations use each seed's confusion counts. A class with no predicted positives receives precision zero.

| Architecture | True class | Precision (%) | Recall (%) | F1 (%) |
| --- | --- | ---: | ---: | ---: |
| ResNet50 | glioma | 97.67 ± 0.35 | 69.75 ± 1.30 | 81.38 ± 0.76 |
| ResNet50 | meningioma | 80.36 ± 0.94 | 90.25 ± 1.64 | 85.01 ± 0.35 |
| ResNet50 | notumor | 87.57 ± 1.10 | 99.75 ± 0.25 | 93.26 ± 0.53 |
| ResNet50 | pituitary | 95.93 ± 0.48 | 98.17 ± 0.14 | 97.03 ± 0.24 |
| InceptionV3 | glioma | 98.98 ± 1.02 | 71.50 ± 2.22 | 83.01 ± 1.28 |
| InceptionV3 | meningioma | 85.23 ± 1.74 | 87.00 ± 1.64 | 86.10 ± 1.56 |
| InceptionV3 | notumor | 80.66 ± 1.32 | 100.00 ± 0.00 | 89.29 ± 0.81 |
| InceptionV3 | pituitary | 96.82 ± 1.45 | 98.42 ± 0.63 | 97.61 ± 0.45 |
| EfficientNetB0 | glioma | 99.12 ± 0.57 | 65.75 ± 0.66 | 79.06 ± 0.61 |
| EfficientNetB0 | meningioma | 79.26 ± 0.61 | 89.42 ± 1.70 | 84.02 ± 0.52 |
| EfficientNetB0 | notumor | 84.55 ± 1.61 | 99.25 ± 0.25 | 91.31 ± 0.83 |
| EfficientNetB0 | pituitary | 94.93 ± 1.02 | 98.17 ± 0.38 | 96.52 ± 0.69 |
| DenseNet121 | glioma | 97.38 ± 0.59 | 64.50 ± 3.63 | 77.55 ± 2.44 |
| DenseNet121 | meningioma | 78.01 ± 1.16 | 83.67 ± 1.66 | 80.74 ± 1.38 |
| DenseNet121 | notumor | 81.62 ± 1.51 | 99.42 ± 0.38 | 89.64 ± 0.85 |
| DenseNet121 | pituitary | 92.55 ± 1.99 | 96.83 ± 0.58 | 94.63 ± 0.91 |
| VGG16 | glioma | 97.25 ± 1.26 | 75.75 ± 2.05 | 85.14 ± 0.94 |
| VGG16 | meningioma | 84.01 ± 1.49 | 94.92 ± 1.66 | 89.12 ± 1.17 |
| VGG16 | notumor | 92.10 ± 1.80 | 99.67 ± 0.14 | 95.72 ± 0.92 |
| VGG16 | pituitary | 97.69 ± 0.60 | 98.50 ± 0.66 | 98.09 ± 0.26 |
| VGG19 | glioma | 94.86 ± 0.47 | 76.83 ± 1.28 | 84.90 ± 0.85 |
| VGG19 | meningioma | 85.94 ± 0.40 | 88.08 ± 2.27 | 86.99 ± 0.95 |
| VGG19 | notumor | 88.48 ± 2.86 | 99.92 ± 0.14 | 93.84 ± 1.68 |
| VGG19 | pituitary | 95.41 ± 0.24 | 98.75 ± 0.25 | 97.05 ± 0.21 |
| ConvNeXt-Tiny | glioma | 98.78 ± 0.99 | 73.67 ± 1.13 | 84.39 ± 0.60 |
| ConvNeXt-Tiny | meningioma | 84.88 ± 0.71 | 96.83 ± 1.28 | 90.46 ± 0.67 |
| ConvNeXt-Tiny | notumor | 91.06 ± 2.12 | 99.75 ± 0.25 | 95.20 ± 1.06 |
| ConvNeXt-Tiny | pituitary | 97.54 ± 0.24 | 99.25 ± 0.25 | 98.39 ± 0.21 |
| Swin-Tiny | glioma | 98.45 ± 0.20 | 74.33 ± 1.15 | 84.71 ± 0.80 |
| Swin-Tiny | meningioma | 82.05 ± 2.32 | 94.33 ± 2.25 | 87.72 ± 0.59 |
| Swin-Tiny | notumor | 94.72 ± 1.44 | 99.83 ± 0.29 | 97.20 ± 0.62 |
| Swin-Tiny | pituitary | 94.68 ± 2.48 | 98.42 ± 0.52 | 96.50 ± 1.05 |

[Per-class CSV](per_class_performance.csv)

## Computational efficiency

The original profiler used each model's seed-123 checkpoint on Apple MPS. It measured batch-1 forward passes with an in-memory synthetic tensor, 15 warm-ups, and 60 synchronized timed repetitions. The latency SD in this table is across those 60 timings. Raw repetition-level timings are unavailable, so latency and GFLOPs are reproduced from the recorded profile. GFLOPs are approximate because the profiler left some operators unsupported. FP32 parameter memory was recalculated from four bytes per parameter and is shown in MiB.

| Architecture | Parameters | Approx. GFLOPs | FP32 parameters (MiB) | Mean ± SD latency (ms) | Median (ms) | P95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ResNet50 | 24,559,172 | 4.111 | 93.69 | 9.526 ± 0.019 | 9.523 | 9.553 |
| InceptionV3 | 25,397,480 | 5.730 | 96.88 | 12.414 ± 0.026 | 12.408 | 12.464 |
| EfficientNetB0 | 4,665,472 | 0.401 | 17.80 | 5.858 ± 0.018 | 5.856 | 5.888 |
| DenseNet121 | 7,480,708 | 2.865 | 28.54 | 10.987 ± 0.019 | 10.987 | 11.021 |
| VGG16 | 134,276,932 | 15.466 | 512.23 | 18.778 ± 0.229 | 18.711 | 19.161 |
| VGG19 | 139,586,628 | 19.628 | 532.48 | 22.279 ± 0.325 | 22.116 | 22.863 |
| ConvNeXt-Tiny | 27,823,204 | 4.470 | 106.14 | 10.240 ± 0.249 | 10.179 | 10.798 |
| Swin-Tiny | 27,522,430 | 4.508 | 104.99 | 13.030 ± 0.713 | 12.933 | 13.026 |

[Efficiency CSV](computational_efficiency.csv) · [Original efficiency profile](../../publication_outputs_ipas/efficiency/efficiency_profile.csv) · [Profiling protocol](../../publication_outputs_ipas/efficiency/efficiency_protocol.txt)

## Sources and verification

- The six CNNs use recovered seed-123 records under `publication_outputs/benchmark_<model>/seed_123/` and original saved evaluation files in the `Final Project Brain Tumor/publication_outputs/` OneDrive backup. The benchmark CSV identifies the calculation source for each seed.
- ConvNeXt-Tiny and Swin-Tiny use the repository's `publication_outputs_modern/benchmark_<model>/seed_<seed>/` records. Both groups were checked against their available saved aggregate and manuscript-table CSVs. [Modern evaluation files](../../publication_outputs_modern/)
- 24 runs were independently recalculated from prediction CSVs. 0 runs used saved evaluation JSONs. The per-seed checks enforce the original model configuration, ordered test paths and labels, and shared train/validation membership among models at the same seed.

Calculated each metric from the saved prediction rows, then compared against the available run JSONs, per-class reports, and aggregate CSVs.

All comparable saved values agree within an absolute tolerance of `1e-10`.
