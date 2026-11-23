# Figure verification record

**Author** Hemish Radadiya  
**Coverage** Stage C runtime verification for ConvNeXt-Tiny and Swin-Tiny, seed 123  
**Status** Provisional original-split results

## Stage C results

Both generator runs exited `0` after strict state-dict loading and verification of all 1,600 ordered test samples. Both checkpoint files matched their committed Git LFS SHA-256 and size. The test filenames and bytes matched the Git tree at `de55744`, and both original seed-123 manifests and prediction CSVs matched the generated coordinate rows. The class order was `glioma`, `meningioma`, `notumor`, `pituitary`, with 400 images per class. The ordered test-set SHA-256 was `d6f444f2662b35efd2d73afe027f7055550fec7f5a5ec613d1b45e7cd42ffa3b`. The original manifests record paths and labels. The Git comparison establishes identity with the repository test data.

| Model | Checkpoint SHA-256 | Top-1 agreement | Maximum absolute probability difference | Mean absolute probability difference |
| --- | --- | --- | --- | --- |
| ConvNeXt-Tiny | `dec0653b498d38cef693e3224b7417ccfe74b3ee96ca01bcf01e13e20d4955d0` | 1,600 / 1,600 | `5.408015823382684e-06` | `7.915031030054439e-08` |
| Swin-Tiny | `9270b44920d75f7053594f38cc127e60ce3c0dbe03e246bafe79c357eaf7711b` | 1,600 / 1,600 | `5.574173202516075e-06` | `1.0844916612063318e-07` |

- **Grad-CAM.** Both runs used `features.7` and checked matching finite activation and gradient tensors with shape `[1, 768, 7, 7]` in NCHW order. Each produced six distinct, finite, nondegenerate maps for four correct cases and both attribution targets on a glioma misclassification. Selected paths, labels, and probabilities matched the saved CSV. Correct cases repeat the same map in the predicted and true columns. Visual review found readable labels, complete overlays, and no clipped panels. Some highlighted regions extend into the image background. The maps show qualitative attribution.
- **PCA and t-SNE.** Each model yielded finite 768-dimensional features, reduced to 50 principal components. Seed-123 Barnes–Hut t-SNE produced 1,600 finite coordinate pairs with nonzero variance on both axes. Visual review confirmed the plot titles, class legend, misclassification markers, axes, and provisional label.
- **Preservation.** Before and after inventories matched for all 14,343 original dataset, checkpoint, evaluation, and earlier figure files by SHA-256, size, and modification time. Both inventories had SHA-256 `2470e9c7d83aceaad9c849a8981a25307a9f3c50a1679060e36d8fe1cd165240`. The packaged Stage C PNGs and CSVs match the newly generated outputs byte for byte. The metadata copies make input paths repository-relative.
- **Warnings and failures.** ConvNeXt-Tiny emitted a nonfatal Fontconfig cache warning. The four PNGs passed visual review. Neither generation run reported a numerical warning or failed. The two intentional guard checks below each returned the expected exit status `1`.

[ConvNeXt-Tiny Stage C metadata](convnext_tiny_stage_c_figure_verification.json) · [Swin-Tiny Stage C metadata](swin_tiny_stage_c_figure_verification.json) · [Artifact audit and PNG hashes](stage_c_artifact_audit.txt)

## Executed Stage C commands

Both CPU generation commands used the original test split and a new output root. The probability tolerance was the default `1e-3`. The runtime recorded Python 3.14.0, PyTorch 2.13.0, TorchVision 0.28.0, NumPy 2.5.2, scikit-learn 1.9.0, Pillow 12.3.0, and Matplotlib 3.11.1.

```sh
env MPLCONFIGDIR=/tmp/mri-stage-c.jOgeBhtb/matplotlib OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 python3 -B generate_fig4_fig5_all_models.py --model convnext_tiny --seed 123 --output figure_review_stage_c_seed123_PROVISIONAL
env MPLCONFIGDIR=/tmp/mri-stage-c.jOgeBhtb/matplotlib OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 python3 -B generate_fig4_fig5_all_models.py --model swin_tiny --seed 123 --output figure_review_stage_c_seed123_PROVISIONAL
```

The first guard check used a disposable ConvNeXt-Tiny bundle containing two swapped same-class test manifest rows. It rejected test row 1 and produced no output. The second used the already populated Stage C output root and refused to overwrite ConvNeXt-Tiny artifacts. The final read-only audit exited `0`.

```sh
env MPLCONFIGDIR=/tmp/mri-stage-c.jOgeBhtb/matplotlib OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 python3 -B generate_fig4_fig5_all_models.py --model convnext_tiny --seed 123 --repo /tmp/mri-stage-c.jOgeBhtb/reordered_manifest --test-dir DatasetNew/Testing --output /tmp/mri-stage-c.jOgeBhtb/unexpected_manifest_output
env MPLCONFIGDIR=/tmp/mri-stage-c.jOgeBhtb/matplotlib OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 python3 -B generate_fig4_fig5_all_models.py --model convnext_tiny --seed 123 --output figure_review_stage_c_seed123_PROVISIONAL
python3 -B /tmp/mri-stage-c.jOgeBhtb/inspect_outputs.py figure_review_stage_c_seed123_PROVISIONAL
python3 -B /tmp/mri-stage-c.jOgeBhtb/hash_originals.py /tmp/mri-stage-c.jOgeBhtb/before.json
python3 -B /tmp/mri-stage-c.jOgeBhtb/hash_originals.py /tmp/mri-stage-c.jOgeBhtb/after.json
cmp /tmp/mri-stage-c.jOgeBhtb/before.json /tmp/mri-stage-c.jOgeBhtb/after.json
```

The audit and inventory scripts are included as [inspect_stage_c_outputs.py](inspect_stage_c_outputs.py) and [hash_original_artifacts.py](hash_original_artifacts.py).

## Existing seed-123 artifacts

The earlier figure generation reports also recorded prediction checks over 1,600 images against the corresponding original evaluation CSV.

| Model | Checkpoint SHA-256 independently checked against Git LFS | Reported top-1 agreement | Reported maximum absolute probability difference |
| --- | --- | --- | --- |
| ConvNeXt-Tiny | `dec0653b498d38cef693e3224b7417ccfe74b3ee96ca01bcf01e13e20d4955d0` | 100% | `5.408015823382684e-06` |
| Swin-Tiny | `9270b44920d75f7053594f38cc127e60ce3c0dbe03e246bafe79c357eaf7711b` | 100% | `5.574173202516075e-06` |

The Phase 1 artifact review matched relative test paths and labels to the split manifests, matched 1,600 finite t-SNE coordinate rows per model to the saved labels and predictions, and cross-checked the selected Grad-CAM cases and confidences. It also reviewed all four PNGs visually. Both models' Grad-CAM used their final feature stage before pooling. The archive does not contain activation or gradient arrays for these images. The PNGs and point CSVs in this package are copies of the original outputs. The two historical JSON reports preserve their values with repository-relative input paths for portability. [ConvNeXt-Tiny report](convnext_tiny_original_figure_verification.json) · [Swin-Tiny report](swin_tiny_original_figure_verification.json)

VGG16's historical Grad-CAM report records a strict load, 100% top-1 parity, and `5.954e-7` maximum absolute probability difference. Its diagnostics record four correct cases and four errors plus masking comparisons. Its t-SNE CSV retains 1,600 labeled coordinates. The underlying weights and original per-image probability CSV are unavailable for new verification.

## Source review

- InceptionV3 preserves the 299-pixel input, four-class auxiliary head and the original pretrained constructor's `transform_input=True` behavior. Evaluation extracts the primary logits.
- DenseNet121 snapshots the `norm5` activation before the subsequent in-place ReLU and captures the gradient from the same point. The same snapshot logic covers VGG's in-place ReLU. Swin's activation and gradient are rearranged from channels-last to channels-first before spatial aggregation. Nonfinite values and unexpected tensor shapes fail generation. A flat map is recorded with a visible annotation and no overlay.
- The generator checks model, experiment, seed, input size, class order, and baseline preprocessing flags against the original config. It checks every ordered test path and label against the original manifest and validates saved class names and finite, normalized probabilities. Strict weight loading and complete top-1 agreement are required. The default probability tolerance is `1e-3`, and the CLI accepts only that tolerance or a stricter one.
- Features come from the input of the final classification layer. The report records the layer and dimension, preprocessing, source and checkpoint hashes, ordered test-set fingerprint, fit settings, command, and library versions. A separate manifest with original per-image hashes would independently establish byte-level identity. The original benchmark manifests record paths and labels.
- A fresh model-specific output directory is claimed after generation in temporary storage. Existing model outputs are rejected by the generator. The verification JSON is placed last. The expected deliverables are two 300 DPI PNGs, a labeled coordinate CSV, and the verification JSON.

| Model | Input | Grad-CAM module | Expected penultimate width |
| --- | --- | --- | --- |
| ResNet50 | 224 × 224 | `layer4` | 512 |
| InceptionV3 | 299 × 299 | `Mixed_7c` | 512 |
| EfficientNetB0 | 224 × 224 | `features.8` | 512 |
| DenseNet121 | 224 × 224 | `features.norm5` | 512 |
| VGG16 | 224 × 224 | `features.28` | 4,096 |
| VGG19 | 224 × 224 | `features.34` | 4,096 |
| ConvNeXt-Tiny | 224 × 224 | `features.7` | 768 |
| Swin-Tiny | 224 × 224 | `features.7` | 768 |

The four benchmark MLPs use the saved `classifier_hidden` setting, which defaults to 512 in the training source. Module names and actual widths are recorded on generation.

## Remaining scope

Runtime evidence covers ConvNeXt-Tiny and Swin-Tiny only. The other six models require recovered original run bundles and a separate run. The current panels use model-specific representative MRIs as indicated on the figures. The generator supports `--shared-cases-file` for a future set with identical examples. No retraining or external upload occurred.
