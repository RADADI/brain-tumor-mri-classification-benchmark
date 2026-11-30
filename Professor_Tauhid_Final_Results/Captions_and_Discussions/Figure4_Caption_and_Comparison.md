# Figure 4 · Grad-CAM

## Caption

Predicted-class Grad-CAM for eight models on the original seed-123 test split. Each pair shows the MRI as resized for inference and its saved attribution overlay. The class labels are the reference labels and match the predictions for these cases. Warmer colors indicate stronger attribution to the predicted class within each map. The original-split results are provisional.

## Comparison

On the shared glioma MRI, VGG16's strongest attribution spans the lower center of the image, while VGG19's peak sits toward the upper left. The displayed meningioma maps emphasize the left side for ResNet50 and the lower center for EfficientNetB0. DenseNet121 shows a broad central response on its pituitary example, and ConvNeXt-Tiny shows two lateral bands. On the no-tumor examples, InceptionV3 emphasizes an elongated central region and Swin-Tiny gives more weight to peripheral regions. Most cases differ across models, and each map has its own normalization, so these observations apply to the selected images.

## Layout

Layout A is recommended for the six-page manuscript. Each pair shows the input on the left and its overlay on the right. Layout B uses the same cases in a 4 × 4 grid with each overlay below its input.
