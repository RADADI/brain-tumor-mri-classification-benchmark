# Experimental run recovery

**Partially completed.** Twelve of the 24 individual run results are verified from accessible original records. Zero additional run records were recovered in this pass. The three-seed benchmark and per-class summaries are the saved original aggregates. Both modern models’ three individual runs were reconciled against their aggregates. The six original CNNs’ seed-123 records were checked from saved predictions. Their other individual runs could not be independently reconciled in this pass.

The following paths are relative to the archived `publication_outputs/` directory. Reads of the small OneDrive artifacts timed out, including the archive-level `all_runs_summary.csv`, `aggregate_mean_std.csv`, and `manuscript_results_table.csv`.

| Model | Missing run directory for seed 42 | Missing run directory for seed 2026 |
| --- | --- | --- |
| ResNet50 | `benchmark_resnet50/seed_42/` | `benchmark_resnet50/seed_2026/` |
| InceptionV3 | `benchmark_inceptionv3/seed_42/` | `benchmark_inceptionv3/seed_2026/` |
| EfficientNetB0 | `benchmark_efficientnetb0/seed_42/` | `benchmark_efficientnetb0/seed_2026/` |
| DenseNet121 | `benchmark_densenet121/seed_42/` | `benchmark_densenet121/seed_2026/` |
| VGG16 | `benchmark_vgg16/seed_42/` | `benchmark_vgg16/seed_2026/` |
| VGG19 | `benchmark_vgg19/seed_42/` | `benchmark_vgg19/seed_2026/` |

For each missing run, `test_metrics.json`, `run_summary.json`, or `test_predictions.csv` can supply the five reported metrics. An archive-level `all_runs_summary.csv` can also supply them if it contains the exact architecture and seed rows. Predictions and the corresponding `split_manifest.csv` allow row-level checks. Confusion matrices and classification reports can cross-check label-based metrics. Macro AUC requires the saved summary or class probabilities.

The workbook has 12 run configurations and actual phase epoch counts for the six modern-model runs. The 12 missing configurations need `config.json`. Actual completed epochs for the six CNNs at **all three seeds** need `training_history.csv` or complete epoch logs. The configured caps remain documented in the workbook.
