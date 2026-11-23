# Leakage-controlled replacement training for the eight-model MRI benchmark

**Author** Hemish Radadiya  
**Status** Preparation only. The dataset split has not been approved, and runtime execution requires explicit authorization.

The replacement benchmark will train all eight models on the same approved group-disjoint split and generate 16 new figure panels. A separate recovery lead in the original project backup may support completing the historical seed-123 figure set without retraining. The historical benchmark retains its provisional status.

## Dataset evidence and count reconciliation

Counts below were reconciled from the saved CSV and JSON files, exact-content Git blob identities at `de55744`, and the saved original run manifests. The pHash graph contains one undirected edge per saved candidate pair and includes only images incident to those edges. No new image-similarity screening or split generation was performed.

| Evidence | Reconciled count and interpretation |
| --- | --- |
| Supplied dataset | 7,200 paths across 5,600 supplied Training and 1,600 supplied Testing files. The Git snapshot contains 7,013 distinct content blobs and 153 multi-file exact-content groups. No group crosses supplied Training and Testing or contains conflicting class labels. |
| Exact deduplication | 187 redundant files removed, including 171 from supplied Training and 16 from supplied Testing. The clean manifest has 7,013 distinct SHA-256 values. |
| Clean train, validation, test | 4,344 train, 1,085 validation, 1,584 test. In class order `glioma, meningioma, notumor, pituitary`, the vectors are `[1120,1109,1025,1090]`, `[280,277,256,272]`, and `[386,398,400,400]`. Exact deduplication reduced the original test count by 14 glioma and 2 meningioma files. These are counts for `DatasetNew_Clean_v2`. |
| Original train–validation exact duplicate groups | **56 for seed 42, 51 for seed 123, 49 for seed 2026.** Grouping original manifest paths by exact Git blob identity gives these counts. ConvNeXt-Tiny and Swin-Tiny manifests agree for each seed and cover all 7,200 paths. The README reverses the seed-42 and seed-2026 counts. Use the corrected mapping in future materials. |
| Saved pHash pairs | 2,835 distinct cross-split edges at the configured Hamming threshold of 5. The saved distances are 0 for 848 edges, 2 for 979, and 4 for 1,008. Identical pHash and identical file bytes measure different things. |
| Candidate graph | 688 connected components across 2,319 candidate images. Of those components, 522 touch Testing. The graph uses the saved cross-split edges. It omits within-split relations, isolated images, and pairs missed by the screen. |
| Mixed labels | 21 direct cross-label edges, including one pHash-identical edge. There are 15 mixed-label components covering 54 candidate images. Fourteen of those components touch Testing. The component and edge counts measure different units. |
| Test-preserving proposal and brightness findings | The separately cited `PROPOSAL_ONLY__DO_NOT_RETRAIN_OR_PUBLISH` manifest, component dispositions, and brightness-specific pair findings were unavailable in the repository and inspected backup paths. Their counts and retained test membership remain unverified. The saved pHash CSV has filenames, labels, partitions, and distances. It contains no evidence identifying a specific intensity transform or a reviewer decision. |

| Clean partitions compared | Candidate pairs | pHash distance 0 | Direct cross-label pairs |
| --- | ---: | ---: | ---: |
| Training–Validation | 909 | 208 | 4 |
| Training–Testing | 1,501 | 504 | 11 |
| Validation–Testing | 425 | 136 | 6 |
| Total | 2,835 | 848 | 21 |

The comment in the clean-data script describes a nearest-candidate report. Its loop records every qualifying cross-split pair, which explains why pair counts are larger than image and component counts. If every current test-linked candidate component were quarantined from development without adjudication, it would affect 1,163 development images, comprising 909 training and 254 validation images. This is exposure under a deliberately conservative assumption. The actual disposition requires review.

[Repository integrity notes](README.md#integrity-audit-and-limitation) · [Exact-dedup report](DatasetNew_Clean_v2/integrity_report.json) · [Clean manifest](DatasetNew_Clean_v2/clean_split_manifest.csv) · [Candidate CSV](DatasetNew_Clean_v2/near_duplicate_candidates_REVIEW.csv) · [Candidate reporting loop](prepare_clean_brain_dataset.py#L124-L147)

## Split approval requirements

**The proposed split cannot be scientifically approved on the available evidence.** The exact-deduplicated split clears the stored exact-hash check. It leaves perceptual overlap, conflicting labels, patient independence, and the actual proposed partitions unresolved.

1. Obtain the exact proposal, its candidate and adjudication tables, the brightness findings with pair identifiers, and its source hashes. Reconcile its counts against the original file inventory and against the screening scope used to produce each count. Preserve the original copies and record every exclusion, canonical representative, and label correction under stable image IDs.
2. Review cross-split and within-split candidates. Compare decoded pixels and use an intensity-normalized candidate screen to surface brightness and contrast variants. Include a documented check for crops, flips, resizing, and compression variants where present. Keep the algorithm, thresholds, and scope with the evidence. Have a second reviewer adjudicate ambiguous pairs and mixed-label components. Record confirmed same-source, distinct, or unresolved decisions, evidence, and reviewer rationale. The reviewers should have no access to model performance during adjudication.
3. Build groups from confirmed exact or same-source image relations and verified patient or study linkage where available. Inspect transitive components before accepting them, particularly those with multiple labels. Resolve conflicting labels for the same underlying image against defensible source evidence or quarantine the unresolved group. Keep legitimate multi-class patient groups intact. Record provenance and the limits of the available patient identifiers. Use a claim limited to the verified degree of group separation if patient identity cannot be established.
4. If the test-preserving approach is approved, retain eligible originals from the supplied test cohort, with one canonical copy per confirmed duplicate image. Place the retained test groups wholly on the test side of the split and exclude every development image linked to those groups from train and validation. Record all exclusions and per-class denominators. The original test cohort was already examined in the historical benchmark. Describe its reuse as a group-disjoint re-evaluation of a previously examined cohort. If it cannot be retained with adequate class coverage and documented provenance, freeze a separately approved test cohort.
5. Freeze one train–validation split within eligible development groups. A proposed deterministic rule is to sort by stable image ID, generate five class-stratified group folds with shuffle enabled and split seed 42, then choose the eligible validation fold closest to 20% of development images per class. Use the sum of absolute per-class fraction deviations as the score and the lowest fold index for ties. Require all four classes in every partition, report achieved image and group counts, and review class coverage before approval. Training seeds never alter membership. [scikit-learn StratifiedGroupKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html)
6. Require a reviewed cohort ledger that accounts for all 7,200 source paths, a frozen manifest of included samples, and a split review record. Verify zero cross-partition exact hashes, confirmed duplicate groups, and available verified patient groups. Every unresolved cross-boundary relation needs an explicit disposition. Record reviewer approval against the manifest SHA-256 and approved scope. Keep source provenance and redistribution rights with the dataset record.

Use a stable manifest schema containing `sample_id, relative_path, sha256, source_partition, corrected_split, class_index, class_name, group_id, provenance_id` plus patient or study grouping information where available. Keep excluded IDs, aliases, original labels, and decisions in the source inventory and adjudication records. Record class counts and group counts, the final ordered test hash, the split-construction parameters, and approval status. Freeze the test manifest before tuning. The screened BDNeuro and Multi-Class MRI cohorts show unresolved overlaps and require separate adjudication before any external evaluation claim. [BDNeuro screening](publication_outputs_ipas/external_validation/overlap_summary.json) · [Multi-Class MRI screening](publication_outputs_ipas/external_validation_multiclass/overlap_summary.json)

## Training source review

| Existing code | Required change in the future replacement entry point |
| --- | --- |
| `brain_tumor_publication_train_resume.py` and `train_modern_baselines.py` | Both use the same image-level train–validation splitter. The original exact check covers supplied train vs test only, and the six-model entry point can continue after an exact overlap warning. Use one shared manifest-driven loader with mandatory approval and integrity checks, explicit train/validation/test partitions, and no original-directory fallback. Model and transform logic can be reused. |
| Phase controls in the training scripts | Freezing parameters leaves modules in training mode, so frozen batch-normalization buffers can still update. The existing selection can also fall back to the initial weights when no validation AUC is finite. Apply the frozen-module policy below and stop a failed phase without publishing a final checkpoint. |
| `--resume` and evaluator | The legacy resume skips a run based on `run_summary.json` and cannot recover the optimizer or random generator state mid-run. The prediction CSV has no explicit image ID. Check run identity against the approved hashes and require epoch-boundary state and keyed predictions. Stage training and scoring so the training job has access to train and validation only. |
| `generate_fig4_fig5_all_models.py` | This helper verifies the original balanced 1,600-image split and emits original-split labels. Reuse its architecture and attribution logic through an explicit replacement-manifest entry point that checks the approved split digest, checkpoint and prediction hashes, and approved class counts. Preserve the original verification contract. |
| `combine_ipas_results.py` | Its defaults depend on historical metrics, efficiency data, external evaluation, and a legacy VGG16 summary. It counts rows per model without establishing unique seeds or shared split provenance. Use a provenance-gated aggregator for the replacement results. |

[Original loader](brain_tumor_publication_train_resume.py#L554-L606) · [Original phase logic](brain_tumor_publication_train_resume.py#L683-L829) · [Modern driver](train_modern_baselines.py#L60-L103) · [Original figure verifier](generate_fig4_fig5_all_models.py#L408-L455) · [Legacy aggregation](combine_ipas_results.py#L22-L48)

## Proposed training configuration

The draft below fixes the common settings for 24 runs. The selected split digest, package lock, training hardware, and pretrained weight hashes are required before the configuration is runnable. Use one preregistered host/backend and FP32 for the benchmark. After authorization, check device memory and determinism with a train/validation-only preflight before freezing the final configuration. Hardware or setting changes discovered in preflight apply to all comparable runs. Capture preprocessing and package versions rather than relying on library defaults across environments. [PyTorch reproducibility guidance](https://github.com/pytorch/pytorch/blob/v2.9.0/docs/source/notes/randomness.rst)

```yaml
split_id: REQUIRED_APPROVED_SPLIT_ID
manifest_sha256: REQUIRED_APPROVED_MANIFEST_SHA256
models: [resnet50, inceptionv3, efficientnetb0, densenet121, vgg16, vgg19, convnext_tiny, swin_tiny]
initial_weights:
  resnet50: ResNet50_Weights.IMAGENET1K_V2
  inceptionv3: Inception_V3_Weights.IMAGENET1K_V1
  efficientnetb0: EfficientNet_B0_Weights.IMAGENET1K_V1
  densenet121: DenseNet121_Weights.IMAGENET1K_V1
  vgg16: VGG16_Weights.IMAGENET1K_V1
  vgg19: VGG19_Weights.IMAGENET1K_V1
  convnext_tiny: ConvNeXt_Tiny_Weights.IMAGENET1K_V1
  swin_tiny: Swin_T_Weights.IMAGENET1K_V1
class_order: [glioma, meningioma, notumor, pituitary]
training_seeds: [42, 123, 2026]
figure_seed: 123
train_batch_size: 16
train_shuffle: true
train_drop_last: true
loader_workers: 0
evaluation_batch_size: 8
evaluation_shuffle: false
evaluation_drop_last: false
precision: fp32
deterministic_algorithms: true
optimizer:
  name: Adam
  betas: [0.9, 0.999]
  eps: 0.00000001
  weight_decay: 0.0
scheduler:
  name: ReduceLROnPlateau
  monitor: validation_main_loss
  mode: min
  factor: 0.5
  patience: 2
loss:
  name: CrossEntropyLoss
  label_smoothing: 0.0
  inception_aux_weight_training_only: 0.4
phase1: {max_epochs: 15, learning_rate: 0.001}
phase2: {max_epochs: 10, learning_rate: 0.00001}
early_stop: {monitor: validation_macro_ovr_auc, patience: 6, min_improvement: 0.0}
input_size: {default: 224, inceptionv3: 299}
resize: {interpolation: bilinear, antialias: true}
normalization: {mean: [0.485, 0.456, 0.406], std: [0.229, 0.224, 0.225]}
training_augmentation: {horizontal_flip_p: 0.5, rotation_degrees: 15, rotation_interpolation: nearest, rotation_fill: 0, brightness: 0.15, contrast: 0.15}
use_clahe_median: false
use_weighted_sampler: false
use_tta: false
evaluation_device: cpu
max_probability_difference: 0.001
```

- Initialize each model from the named TorchVision ImageNet weight enum. Record the local weight file SHA-256 and TorchVision version in the locked environment before training. Record RNG seeds and state for Python, NumPy, torch, the device, and the data loader. Record OS, driver, libraries, CPU/GPU, determinism flags, and commands. RGB conversion precedes square resizing. Training then applies horizontal flips, rotation, color jitter, tensor conversion, and normalization in that order. Eval uses only resizing, tensor conversion, and normalization after RGB conversion. Keep the required Inception input size and forward transform. The training-only dropped remainder avoids a singleton Inception auxiliary batch. Validation and test include every sample.
- In phase one, update the specified head. In phase two, start from the best phase-one checkpoint and update the head and stated final stages with a fresh Adam optimizer and scheduler. Keep frozen batch-normalization modules and stochastic layers in frozen stages in eval mode after setting the trainable stages to training mode. Keep the Inception auxiliary head trainable as specified below. Log trainable parameter counts and batch-normalization behavior for each phase.
- Use validation macro one-vs-rest AUC for early stopping and selection. Within a phase keep the first epoch on exact ties. For the final snapshot, the proposed rule chooses the higher validation AUC of the two phase-best checkpoints, with the earlier snapshot on a tie. The original script always finalized phase two, so record this protocol change. Require finite validation loss and AUC and support for all four classes. Use only main logits for validation and test.

| Model | Trainable head in phase one | Additional trainable stage in phase two | Fig. 4 target | Fig. 5 classifier input width |
| --- | --- | --- | --- | ---: |
| ResNet50 | Four-class MLP in `fc` | `layer4` | `layer4` | 512 |
| InceptionV3 | Four-class MLP in `fc` plus four-class `AuxLogits.fc` in the trainable auxiliary module | `Mixed_7a`, `Mixed_7b`, `Mixed_7c` | `Mixed_7c` | 512 |
| EfficientNetB0 | Four-class MLP in `classifier` | Last two feature modules | `features.8` | 512 |
| DenseNet121 | Four-class MLP in `classifier` | `features.denseblock4` and `features.norm5` | `features.norm5` | 512 |
| VGG16 | Existing classifier with four-class final linear | Last 10 entries of `features` | `features.28` | 4,096 |
| VGG19 | Existing classifier with four-class final linear | Last 10 entries of `features` | `features.34` | 4,096 |
| ConvNeXt-Tiny | Existing classifier with four-class `classifier[2]` | Last two feature modules | `features.7` | 768 |
| Swin-Tiny | Four-class linear `head` | Last two feature modules | `features.7`, permute NHWC to NCHW | 768 |

Use Dropout(0.4), Linear to 512, ReLU, Dropout(0.3), and Linear to four logits for the four MLP heads. Keep InceptionV3's `transform_input=True`, 299 × 299 input, and auxiliary structure. This benchmark compares model configurations under a shared protocol. Head sizes, fine-tuned capacity, and input resolution vary by model. [CNN architectures and phase modules](brain_tumor_publication_train_resume.py#L417-L542) · [Modern architectures and phase modules](train_modern_baselines.py#L17-L48)

## Run artifacts, recovery, and validation

Write each corrected run under a fresh `replacement_benchmark/<approved_split>/<protocol>/<model>/seed_<seed>/`. Record the approval and protocol fingerprints in every artifact. Hold the test manifest and data outside the training job. Score the frozen checkpoints only after the protocol and model selection for all 24 runs are locked.

| Artifact | Required record |
| --- | --- |
| Configuration and environment | Resolved config, class map, code revision or source hash, initialization weight ID and SHA-256, environment lock, split and protocol hashes, exact commands, seeds, file and group counts. |
| Checkpoints | Save `best_phase1.pth`, `best_phase2.pth`, and an immutable `final_model.pth` for the chosen weights. Stash epoch-boundary model, optimizer, scheduler, early-stop state, RNG and sampler state in a separate resume checkpoint. Record selected phase, epoch, AUC, and SHA-256 for each retained file. Use temporary-file writes with atomic publication. |
| Resume and completion | Resume only the identical model, seed, split, config, initialization, and source revision. Validate checkpoint digests before continuing. An interrupted or nonfinite run remains incomplete. Mark a run complete after the expected artifacts, strict load, and finalized evaluation records are present. |
| Evaluation | Save ordered sample ID, relative path, image SHA-256, ground truth, prediction, and full-precision softmax values in class order. Include inspection of duplicates and set equality, checkpoint SHA-256, split SHA-256, backend, and tolerance. Retain training histories, JSON metrics, per-class reports, confusion and ROC outputs, and stdout/stderr. |

Budget for up to 600 training epochs across the 24 runs. The historical FP32 weight sizes imply about 4.7 GB for 24 final files and 14.1 GB for three copies per run. Reserve approximately 30–50 GB for training-resume state, environment, figures, and logs. Establish wall time and actual peak memory in the authorized preflight. Use strict CPU loading of the frozen state dict for both the canonical evaluator and the figure replay. Independently recompute metrics from the keyed evaluation CSV. Require the replay to reproduce every top-1 class, finite probabilities summing to one, and maximum absolute probability difference at most `1e-3`. Report mean difference, mismatched sample IDs if any, image digests, and reference hashes. A failed replay blocks the associated figure set.

## Figure generation and manuscript outputs

1. **Fig. 4.** Use the replacement seed-123 checkpoint for every architecture. Freeze the shared case list from the verified corrected test predictions before examining attribution maps. For each true class, prefer a case correctly classified by all eight models. Compute the mean saved top-1 confidence across models for each eligible case, select the case closest to the median of those means, and break ties by stable sample ID. Apply the same rule to glioma cases misclassified by all models when available. Supplement missing classes or error examples with clearly labeled model-specific median-confidence cases. Record IDs, exact hashes, true and predicted labels, confidence, target layer, and map diagnostics. Use the run's evaluation preprocessing and main logits. Capture DenseNet activations and gradients at the same point before its in-place ReLU. Check activation and gradient shape, reject nonfinite maps, and label flat maps without an overlay. Inspect every PNG and describe the maps as qualitative attribution without independent segmentation validation. [Grad-CAM implementation](generate_fig4_fig5_all_models.py#L271-L314)
2. **Fig. 5.** Extract finite pre-terminal features for the entire approved test set in manifest order. Save keyed raw feature arrays, PCA metadata and coordinates, and the t-SNE CSV. Use `min(50, n_samples - 1, feature_width)` PCA components followed by a two-dimensional Barnes–Hut t-SNE with PCA initialization, perplexity 30, automatic learning rate, seed 123, and at most 1,500 iterations. Confirm the approved cohort supports the declared perplexity before opening test results. Use consistent class colors and marker shapes across models and mark misclassifications. Each model's separately fitted embedding is exploratory. [Current PCA and t-SNE implementation](generate_fig4_fig5_all_models.py#L366-L400)
3. **Manuscript results.** Require exactly one verified run for every model × seed combination and the same approved split and protocol hashes for all 24 runs. Recompute accuracy, macro precision/recall/F1, weighted F1 and macro one-vs-rest AUC from the keyed predictions. Generate the per-class report, confusion matrices, and ROC plots. Export `all_runs_summary.csv`, `aggregate_mean_std.csv`, `manuscript_results_table.csv`, and a matching LaTeX fragment. Report mean and sample SD across seeds and the denominator by class. Seed SD describes run variability on a shared test set. If uncertainty intervals are used, account for image grouping in their estimation. Profile corrected checkpoints under one documented hardware protocol if retaining latency and efficiency comparisons.
4. Update methods, split composition and exclusion counts, class definitions, abstract, results, captions, and limitations from the replacement protocol. Any retained ablation and external validation claims need their own corrected evidence. Archive the sixteen 300 DPI panels, machine-readable figure data, all selected-case records, and the verification report under the approved split identifier.

## Original checkpoint recovery lead

OneDrive's local sync listing contains the original `Final Project Brain Tumor/publication_outputs/` under `~/Library/CloudStorage/OneDrive-LamarUniversity/`. All six CNNs have listings at seeds 42, 123, and 2026 for `final_model.pth`, `best_phase2.pth`, `config.json`, `split_manifest.csv`, `test_predictions.csv`, `test_metrics.json`, and `run_summary.json`. The original aggregate CSVs are listed as well.

| Seed-123 subdirectory under the backup | Listed final checkpoint bytes |
| --- | ---: |
| `benchmark_resnet50/seed_123/` | 98,552,219 |
| `benchmark_inceptionv3/seed_123/` | 101,930,979 |
| `benchmark_efficientnetb0/seed_123/` | 18,957,419 |
| `benchmark_densenet121/seed_123/` | 30,521,353 |
| `benchmark_vgg16/seed_123/` | 537,119,451 |
| `benchmark_vgg19/seed_123/` | 558,360,225 |

The six seed-123 final weights total 1,345,441,646 bytes and exactly match the historical size records. The files are marked `dataless` by macOS, so these are listings only. The VGG19 configuration and manifest sizes differ from the other five, which makes checking their actual contents especially important. If historical figure completion is separately authorized, hydrate only the necessary original run bundles, verify model, seed, data order, and prediction parity, and use the original figure helper with the original test split. The existing four and any recovered historical panels remain provisional.

**Approval needed before execution** Supply the missing proposal and adjudication evidence or authorize the review needed to produce it. Approve the finalized split by manifest digest and explicitly authorize the replacement runtime. This plan does not authorize downloading or evaluating the original backup checkpoints.
