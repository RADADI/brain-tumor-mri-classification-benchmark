# IEEE figure revision

Figures 4 and 5 use the original seed-123 experiment artifacts. The results remain **PROVISIONAL** because the dataset integrity review has yet to establish a leakage-free split.

## Output inventory

Paths are relative to `paper_figures_professor_revision/`. Both figures are designed for a 7.16-inch-wide double-column placement. The PNGs have a white background and 600 DPI. Figure 5's PDF uses vector marks and text. The Grad-CAM PDFs use vector text and embed the saved raster MRI panels.

| Deliverable | Files | Export size |
| --- | --- | --- |
| Figure 5 · Eight-model PCA to t-SNE comparison | [Figure5_PCA_tSNE/figure5_eight_models.png](Figure5_PCA_tSNE/figure5_eight_models.png) · [PDF/figure5_eight_models.pdf](PDF/figure5_eight_models.pdf) · [Figure5_PCA_tSNE/figure5_caption.txt](Figure5_PCA_tSNE/figure5_caption.txt) | 7.16 × 3.82 in · 4,296 × 2,292 px |
| Figure 4 · Layout A, side-by-side pairs | [Figure4_GradCAM/figure4_layout_A.png](Figure4_GradCAM/figure4_layout_A.png) · [PDF/figure4_layout_A.pdf](PDF/figure4_layout_A.pdf) · [Figure4_GradCAM/figure4_caption.txt](Figure4_GradCAM/figure4_caption.txt) | 7.16 × 2.51 in · 4,296 × 1,506 px |
| Figure 4 · Layout B, 4 × 4 image grid | [Figure4_GradCAM/figure4_layout_B.png](Figure4_GradCAM/figure4_layout_B.png) · [PDF/figure4_layout_B.pdf](PDF/figure4_layout_B.pdf) · same caption | 7.16 × 4.98 in · 4,296 × 2,988 px |
| Figure 1 · Source status | [Figure1/README.md](Figure1/README.md) | Source gap documented |
| IEEEtran inclusion examples | [ieee_figure_snippets.tex](ieee_figure_snippets.tex) | Two `figure*` blocks and main captions |

Layout A places the MRI on the left and its overlay on the right. It uses about half the page height of Layout B at the same width. Layout B pairs MRI and Grad-CAM vertically, with labeled rows and tiles about 21% wider. The snippet defaults to Layout A for the six-page paper.

The three PDFs were rendered and visually checked at the intended width. The LaTeX graphic paths and captions were checked locally. Page placement in the existing manuscript remains unverified.

## Short comparative discussion

**Figure 4.** On the shared glioma MRI, VGG16's strongest attribution spans the lower center of the image, while VGG19's peak sits toward the upper left. The displayed meningioma maps emphasize the left side for ResNet50 and the lower center for EfficientNetB0. DenseNet121 shows a broad central response on its pituitary example, and ConvNeXt-Tiny shows two lateral bands. On the no-tumor examples, InceptionV3 emphasizes an elongated central region and Swin-Tiny gives more weight to peripheral regions. Most cases differ across models, and each map has its own normalization, so these observations apply to the selected images.

**Figure 5.** No-tumor samples form a visibly distinct group in several models, especially InceptionV3 and both VGG models. Glioma and meningioma points overlap around the center in ResNet50, InceptionV3, EfficientNetB0, and DenseNet121, where many of the misclassification rings appear. VGG16 and VGG19 show several distinct class arms with overlap near their junctions. ConvNeXt-Tiny and Swin-Tiny show multiple areas where tumor classes intermingle, alongside locally separated pockets. Each embedding was fitted independently. Generalization and model ranking require separate evidence.

## Source verification

**Figure 5.** Each panel includes all 1,600 rows in the corresponding saved coordinate CSV, with 400 MRIs per class and a ring wherever the saved prediction differs from the reference label. The coordinates were plotted directly in common axis windows. Each CSV matched its generator copy byte for byte, and every row's ordered test path, reference class, and prediction matched the seed-123 split manifest and prediction CSV. The ConvNeXt-Tiny and Swin-Tiny panels use the archived Stage C exports. The VGG16 panel uses the verified seed-123 export selected in the previous figure delivery. The [coordinate archive](../professor_figure_delivery/Fig5_PCA_tSNE/) and [generator verification records](../professor_figure_delivery/Verification/) identify the underlying data and embedding settings.

**Figure 4.** Both layouts use the same crops from the [saved Grad-CAM figures](../professor_figure_delivery/Fig4_GradCAM/), with the original MRI input panel and the corresponding predicted-class overlay. Each crop preserves the saved image framing and attribution colors. The ordered test-image digest matched all eight verification records. For each selected row, the MRI crop was checked against the source MRI, and the predicted class, reference class, confidence, and target layer were checked against the saved records. All selected overlays have a finite, spatially varying attribution map. The two archived spatially constant VGG19 maps are distinct from the glioma example used here.

| Panel | Model | Reference and predicted class | Test-relative MRI | Saved row (1-based) | Target layer |
| --- | --- | --- | --- | ---: | --- |
| (a) | ResNet50 | Meningioma | `meningioma/Te-me_185.jpg` | 2 | `layer4` |
| (b) | InceptionV3 | No tumor | `notumor/Te-no_196.jpg` | 3 | `Mixed_7c` |
| (c) | EfficientNetB0 | Meningioma | `meningioma/Te-aug-me_4.jpg` | 2 | `features.8` |
| (d) | DenseNet121 | Pituitary | `pituitary/Te-pi_231.jpg` | 4 | `features.norm5` |
| (e) | VGG16 | Glioma | `glioma/Te-gl_100.jpg` | 1 | `features.28` |
| (f) | VGG19 | Glioma | `glioma/Te-gl_100.jpg` | 1 | `features.34` |
| (g) | ConvNeXt-Tiny | Pituitary | `pituitary/Te-pi_104.jpg` | 4 | `features.7` |
| (h) | Swin-Tiny | No tumor | `notumor/Te-no_328.jpg` | 3 | `features.7` |

After export, all 1,664 figure source files matched their pre-render SHA-256 hashes. The worktree changes are confined to this output folder. The original research was preserved.
