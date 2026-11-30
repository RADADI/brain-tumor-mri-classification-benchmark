# Manuscript Tables 3–5 · Reconciliation status

**Partially completed.** The current manuscript PDF or LaTeX source was unavailable in the inspected local materials. Table numbers, titles, model lists, units, and the averaging behind any manuscript column labeled only “F1” or “AUC” remain unverified. The workbook retains three descriptive review tables for the benchmark, per-class performance and efficiency.

## What the saved results establish

| Metric | Verified definition |
| --- | --- |
| Class F1 | Harmonic mean of precision and recall for one class, computed from predicted class labels. |
| Macro F1 | Unweighted arithmetic mean of the four class F1 scores within one seed. The aggregate then takes the mean and sample SD across three seeds. |
| Class AUC | Area under the ROC curve for one class against all other classes, calculated from the saved probability for that class. |
| Macro AUC | Unweighted mean of the four class one-vs-rest AUCs within one seed. The saved export records this as `auc_macro_ovr`. The aggregate then takes the mean and sample SD across seeds. |

The local `publication_outputs_modern/manuscript_results_table.csv` is a two-model export. Its comparable values agree with `research_paper_results/Experimental_Tables/eight_model_benchmark.csv` within an absolute tolerance of 1e-10. Means are percentages and sample SDs are percentage points.

| Model | Accuracy | Macro F1 | Macro one-vs-rest AUC |
| --- | ---: | ---: | ---: |
| ConvNeXt-Tiny | 92.38% ± 0.47 | 92.11% ± 0.49 | 98.43% ± 0.04 |
| Swin-Tiny | 91.73% ± 0.22 | 91.53% ± 0.24 | 98.23% ± 0.10 |

Each class has 400 test images per seed. On this balanced set, macro F1 and support-weighted F1 coincide, and macro recall equals accuracy. These are potential redundancies if the manuscript repeats them on the same cohort. The per-class F1 rows and class ROC areas represent quantities for individual classes. Whether any manuscript tables duplicate information or use a different cohort or averaging method depends on the actual table cells and captions.

## Evidence required

The current manuscript PDF pages or the LaTeX sources for Tables 3–5, including captions and nearby methods text, are sufficient to check correspondence and document discrepancies. Performance values in the workbook were preserved.
