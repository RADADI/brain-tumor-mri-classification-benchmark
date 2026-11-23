# Checkpoint recovery and replacement experiment plan

**Author** Hemish Radadiya

## Restore original runs for the provisional figure set

The working tree, ignored-file inventory, local Git history and LFS inventory contain the two modern runs at all three original seeds. No original six-CNN benchmark run directory was found. The saved modern manifests identify the prior project root as `~/Downloads/Final Project Brain Tumor/`, consistent with the run instructions. That root and the expected output directories were absent from the accessible project and backup paths inspected. Other machines and private backup locations still require confirmation.

| Model | Original seed-123 run directory | Historical final weight size |
| --- | --- | --- |
| ResNet50 | `publication_outputs/benchmark_resnet50/seed_123/` | 98,552,219 bytes |
| InceptionV3 | `publication_outputs/benchmark_inceptionv3/seed_123/` | 101,930,979 bytes |
| EfficientNetB0 | `publication_outputs/benchmark_efficientnetb0/seed_123/` | 18,957,419 bytes |
| DenseNet121 | `publication_outputs/benchmark_densenet121/seed_123/` | 30,521,353 bytes |
| VGG16 | `publication_outputs/benchmark_vgg16/seed_123/` | 537,119,451 bytes |
| VGG19 | `publication_outputs/benchmark_vgg19/seed_123/` | 558,360,225 bytes |

For each row, recover the original `final_model.pth`, `config.json`, `test_predictions.csv`, and `split_manifest.csv`. Also retain `test_metrics.json`, classification reports, `run_summary.json`, training history, and three-seed aggregate outputs for independent benchmark verification. File sizes from the efficiency profile are search clues. Run provenance and probability parity are the acceptance criteria. A recovered `best_phase2.pth` can be evaluated if it belongs to the same benchmark, since the trainer restores the best phase-two state before saving final weights. The legacy `outputs_pytorch_NewDataset/<model>/<model>_final.pth` convention identifies other possible copies whose run identity must be established. A documented IPAS archive command included the modern and IPAS output roots, so inspect its contents before relying on it for the original six.

## Dataset readiness for replacement experiments

**Retraining is blocked pending split review.** The clean manifest records 7,013 unique SHA-256 values from 7,200 original images. Its test partition has 1,584 images after exact deduplication. The saved cross-split perceptual screen contains 2,835 candidate pairs, including 848 pHash-identical pairs. A graph of the saved cross-split candidate edges contains 688 connected components, 15 with multiple class labels. There are 21 direct cross-label candidate pairs. Similarity is a screening result, and candidate edges still require adjudication. The repository README documents 49, 51, and 56 original train–validation exact duplicate groups at seeds 42, 123, and 2026.

The supplied task cites brightness-transformed candidates and a test-preserving proposal marked `PROPOSAL_ONLY__DO_NOT_RETRAIN_OR_PUBLISH`. I could verify the repository's pHash candidate inventory. The proposal, brightness-specific adjudication records, and a validated group split were unavailable in the inspected repository and local paths. Patient-level independence remains unverified.

## Replacement training after split approval

1. Confirm image provenance, license, class definitions, and patient or study identifiers where available. Adjudicate exact duplicates, near duplicates, brightness or contrast variants, and mixed-label clusters with documented decisions. Include within-split comparisons where needed to construct the full groups. Resolve or quarantine label conflicts before freezing membership.
2. Assign complete verified groups to train, validation, and test. Preserve the original test membership only where that is compatible with group separation. Review prospective class and group counts, audit exact and perceptual overlap across all boundaries, and document residual uncertainty about patient independence. Freeze a versioned manifest with per-image SHA-256, label, group ID, provenance, and split. Obtain split approval before any training.
3. Run all eight architectures at seeds 42, 123, and 2026 under a documented benchmark and a fixed approved held-out test set. Keep validation-based selection separate from test evaluation. Pin a compatible PyTorch and TorchVision environment and record device versions, preprocessing, sample ordering, optimizer settings, and stopping criteria. Plan for 24 runs. Retaining three weight files per run would use roughly 14 GB at the observed checkpoint sizes. Reserve at least 20 GB for weights, outputs, and environment overhead, and schedule access to a GPU or MPS device with enough memory for VGG and 299-pixel Inception. Measure actual runtime and memory after authorization.
4. Archive configuration, split and image hashes, epoch histories, checkpoint hashes and weights, per-image class probabilities, evaluation metrics and reports, and three-seed summaries. Generate both figure panels for each verified model under the corrected protocol. Update manuscript methods, dataset counts, mean and standard deviations, confusion and ROC plots, figures, abstract, limitations, and model comparisons from the corrected runs. Rerun any retained ablations on the same approved split.
