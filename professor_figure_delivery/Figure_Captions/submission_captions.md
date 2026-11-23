# Figure captions

## Fig. 4 · Grad-CAM

Qualitative class-score attribution for original seed-123 MRI models. Each row shows the MRI as resized for inference with predicted- and reference-class attribution. Correct cases use the same target for both maps. Models use their recorded final spatial feature layers and may show different representative cases. Cases are selected near the corresponding median saved confidence. The figure includes a glioma error where available. VGG19’s selected meningioma and pituitary cases produced finite, spatially constant Grad-CAM values. The figure labels both cases and shows the MRI without a heatmap. Tumor localization was not independently validated. Original-split results are provisional.

## Fig. 5 · PCA and t-SNE

Two-dimensional t-SNE of original seed-123 penultimate classifier features on the original test images. For each model, PCA retains 50 components before fitting t-SNE separately. The updated figures use PCA initialization, perplexity 30, an automatic learning rate, and random seed 123. Color and marker shape denote the true class. Black rings mark errors. The plots are exploratory and use the provisional original split.

## Historical VGG16

The files labeled HISTORICAL_PROVISIONAL reproduce the earlier seed-123 VGG16 artifact bytes. Grad-CAM shows correct and error cases in separate images using the final VGG16 convolution. The earlier t-SNE plot uses 4,096-dimensional penultimate features reduced to 50 principal components. The sidecars contain the historical prediction checks. The filenames and this caption carry the provisional label.
