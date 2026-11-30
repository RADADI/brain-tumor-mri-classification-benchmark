# Figure 5 · PCA and t-SNE

## Caption

Two-dimensional t-SNE of penultimate features from eight models on the same 1,600 original seed-123 test MRIs. For each model, 50 principal components were retained before fitting t-SNE separately. Color and shape indicate the reference class. Open black rings mark misclassified cases. These exploratory results use the provisional original split.

## Comparison

No-tumor samples form a visibly distinct group in several models, especially InceptionV3 and both VGG models. Glioma and meningioma points overlap around the center in ResNet50, InceptionV3, EfficientNetB0, and DenseNet121, where many of the misclassification rings appear. VGG16 and VGG19 show several distinct class arms with overlap near their junctions. ConvNeXt-Tiny and Swin-Tiny show multiple areas where tumor classes intermingle, alongside locally separated pockets. Each embedding was fitted independently. Generalization and model ranking require separate evidence.
