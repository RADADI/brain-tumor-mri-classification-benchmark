# Four-class MRI classification benchmark

**PROVISIONAL.** These are the original image-level experiments. Exact duplicates crossed the development training and validation partitions. Perceptual overlap and patient independence remain unresolved. The materials are for methodological review.

## Results and figures

| File | Contents |
| --- | --- |
| [Benchmark](results/eight_model_benchmark.csv) | Accuracy, macro precision, macro recall, macro F1 and macro one-vs-rest AUC. Each row reports the mean and sample SD across seeds 42, 123 and 2026. |
| [Individual seed results](results/individual_seed_results.csv) | Saved or independently checked values for 12 accessible model-seed runs. The remaining rows identify unavailable run-level evidence. The archived three-seed aggregates include all 24 runs. |
| [Per-class performance](results/per_class_performance.csv) | Precision, recall, F1 and support for glioma, meningioma, no tumor and pituitary. Each seed uses the same 1,600 test images, 400 per class. |
| [Computational efficiency](results/computational_efficiency.csv) | Seed-123 parameter counts, approximate GFLOPs and FP32 parameter storage. Latency is from 60 synchronized batch-1 forward passes on Apple MPS, following 15 warm-ups. The SD is across those timings. |
| [Figure 5](figures/figure5_eight_models.pdf) | Saved seed-123 PCA/t-SNE composite. The [coordinate CSV](results/figure5_coordinates.csv) preserves all 12,800 points, reference labels, predicted labels and ring indicators. |
| [Figure notes](figures/README.md) | Caption, exploratory interpretation and Figure 4 availability. |

All classification rates in the CSV files use fractions on the 0–1 scale. Class F1 is the harmonic mean of precision and recall for one class. Macro F1 is the unweighted mean of four class F1 values. Macro AUC averages the four one-vs-rest ROC AUCs computed from the saved probabilities. Seed-level scores are averaged only after those within-seed computations.

## Reproducibility

[Code](code/) includes the historical CNN and modern-model runners, figure generator, efficiency profiler, and dataset audit helper. The original benchmark used ImageNet initialization, batch size 16, a 20% stratified image-level validation split of 5,600 supplied development files, and a fixed supplied test partition. Inputs were 299 × 299 for InceptionV3 and 224 × 224 for the other models. The two training phases used up to 15 and 10 epochs, with initial learning rates of 0.001 and 0.00001. Early stopping used a patience of six epochs. The benchmark used Adam and single-view test evaluation.

The MRI file counts are consistent with the publicly listed Brain Tumor MRI Dataset on Kaggle. Exact source version and redistribution rights remain unverified. For an authorized local copy, the expected dataset layout is `DatasetNew/Training/{glioma,meningioma,notumor,pituitary}` and the same subfolders under `DatasetNew/Testing/`. Order the test records according to the saved split manifest. Follow the original preprocessing and seeds in the code when reviewing the protocol.

For a local environment, use compatible Python, PyTorch and torchvision builds for the target device and install the [remaining dependencies](code/requirements.txt). CLI help exposes input paths, model controls and output options.

```bash
cd code
python brain_tumor_publication_train_resume.py --help
python train_modern_baselines.py --help
python generate_fig4_fig5_all_models.py --help
python profile_efficiency.py --help
python prepare_clean_brain_dataset.py --help
```

Given authorized prediction, image and checkpoint inputs, the figure verification entry point is `python code/generate_fig4_fig5_all_models.py --repo RUN_ROOT --model all --seed 123 --output REVIEW_OUTPUT`. The figure verifier expects the original run config, split manifest, saved predictions and checkpoint under `publication_outputs/benchmark_<model>/seed_123/` for the CNNs or `publication_outputs_modern/benchmark_<model>/seed_123/` for ConvNeXt-Tiny and Swin-Tiny. Raw MRI files, model weights and private per-image run bundles are excluded from this copy. A full end-to-end reproduction requires those original artifacts and a compatible software environment. The CSVs and Figure 5 can be inspected independently of the training environment.
