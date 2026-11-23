# Reproducible Deep Learning for Four-Class Brain Tumor MRI Classification

**Authors** Hemish Radadiya, Md Maklachur Rahman, and Tauhidul Alam

**PROVISIONAL: Original experiments, not leakage-corrected.**

This folder contains the original seed-123 Grad-CAM and PCA/t-SNE figures for all eight architectures, with tables for the recorded benchmark and computational profiles. The original image-level splits were affected by duplicate-image leakage between training and validation. Perceptual overlap and patient independence remain under review.

## Figures

| Architecture | Model family | Fig. 4 | Fig. 5 |
| --- | --- | --- | --- |
| ResNet50 | Residual convolutional network | [Grad-CAM](Fig4_GradCAM/resnet50.png) | [PCA/t-SNE](Fig5_PCA_tSNE/resnet50.png) |
| InceptionV3 | Multi-scale Inception convolutional network | [Grad-CAM](Fig4_GradCAM/inceptionv3.png) | [PCA/t-SNE](Fig5_PCA_tSNE/inceptionv3.png) |
| EfficientNetB0 | Compound-scaled convolutional baseline | [Grad-CAM](Fig4_GradCAM/efficientnetb0.png) | [PCA/t-SNE](Fig5_PCA_tSNE/efficientnetb0.png) |
| DenseNet121 | Densely connected convolutional network | [Grad-CAM](Fig4_GradCAM/densenet121.png) | [PCA/t-SNE](Fig5_PCA_tSNE/densenet121.png) |
| VGG16 | 16-layer convolutional network | [Grad-CAM](Fig4_GradCAM/vgg16.png) | [PCA/t-SNE](Fig5_PCA_tSNE/vgg16.png) |
| VGG19 | 19-layer convolutional network | [Grad-CAM](Fig4_GradCAM/vgg19.png) | [PCA/t-SNE](Fig5_PCA_tSNE/vgg19.png) |
| ConvNeXt-Tiny | Modern convolutional network | [Grad-CAM](Fig4_GradCAM/convnext_tiny.png) | [PCA/t-SNE](Fig5_PCA_tSNE/convnext_tiny.png) |
| Swin-Tiny | Hierarchical shifted-window vision transformer | [Grad-CAM](Fig4_GradCAM/swin_tiny.png) | [PCA/t-SNE](Fig5_PCA_tSNE/swin_tiny.png) |

**Fig. 4. Grad-CAM on representative original test MRIs.** Each row shows the resized MRI, the predicted-class attribution and the true-class attribution. The seed-123 cases are model-specific and include a glioma misclassification where available. The two VGG19 cases labeled “No spatial variation in Grad-CAM” retain the original images and labels. The maps are qualitative attributions.

**Fig. 5. PCA and t-SNE of seed-123 penultimate features.** Each plot uses the original 1,600 test images. Model features were reduced to 50 principal components, then embedded separately in two dimensions with PCA initialization, perplexity 30, automatic learning rate and seed 123. The class colors and shapes represent ground truth. Black rings mark misclassifications. The plots are exploratory feature visualizations.

## Experimental tables

- [Experimental results and methods](Experimental_Tables/experimental_results_summary.md)
- [Eight-model benchmark](Experimental_Tables/eight_model_benchmark.csv)
- [Per-class performance](Experimental_Tables/per_class_performance.csv)
- [Computational efficiency](Experimental_Tables/computational_efficiency.csv)

## Original evaluation settings

The four classes are glioma, meningioma, no tumor (`notumor`), and pituitary tumor. The supplied data had 5,600 development images and 1,600 test images, with 400 test images per class. The original runs created a 20% stratified image-level validation split from development data using seeds **42, 123, and 2026**. The test set was shared across runs. Figure panels use seed **123**. Benchmark mean and sample SD use the three original seeds when complete. The efficiency profile uses seed-123 weights and repeated batch-1 timing.

All models used ImageNet initialization and four-class heads. Evaluation used RGB conversion, square resizing, and ImageNet normalization. Input resolution was 299 × 299 for InceptionV3 and 224 × 224 for the others. The recorded benchmark used batch size 16, Adam, cross-entropy, a validation-loss plateau scheduler, and validation macro one-vs-rest AUC for checkpoint selection. The two phases used up to 15 epochs at `1e-3` and up to 10 epochs at `1e-5`. Baseline evaluation used a single view per image.

[Repository reproducibility notes and integrity limitations](../README.md)
