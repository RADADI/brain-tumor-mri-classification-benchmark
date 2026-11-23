# Brain tumor MRI figure review

**Author** Hemish Radadiya  
**For** Professor Dr. Tauhidul Alam  
**Status** Provisional original-split results

This package contains four runtime-verified seed-123 PNGs for provisional review. ConvNeXt-Tiny and Swin-Tiny each have a Grad-CAM figure and a t-SNE figure of features reduced by PCA. Use the files ending in `_stage_c_seed123.png`. The earlier copies remain under their original filenames. The original run bundles for six architectures are missing, so their 12 requested panels are pending. VGG16 also has historical plots in the research repository, with partial evaluation evidence.

- [Figure files and status by model](Verification/figure_inventory.md)
- [Draft Overleaf captions and image paths](Figure_Captions/captions.md)
- [Stage C verification, exact commands, and source review](Verification/verification_report.md)
- [Checkpoint recovery and replacement experiment plan](Verification/recovery_and_replacement_plan.md)

The original image-level split had exact duplicate leakage across training and validation. Perceptual overlap and patient independence remain unresolved. The Grad-CAM overlays show qualitative model attribution. Independent localization validation would require expert annotations. The t-SNE plots show exploratory feature structure. The figures are suitable for provisional review, with final manuscript use subject to dataset and figure review.
