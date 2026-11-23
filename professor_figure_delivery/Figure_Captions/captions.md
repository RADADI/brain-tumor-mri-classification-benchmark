# Draft figure captions

## Fig. 4 · Grad-CAM

Grad-CAM overlays for the seed-123 ConvNeXt-Tiny and Swin-Tiny models on representative MRI images from the original image-level test split. Each row displays the MRI as resized for inference, the predicted-class attribution, and the true-class attribution. The two maps coincide when the true and predicted classes agree. Each model shows one correct case per class and one glioma misclassification, selected by proximity to the corresponding median confidence in the saved predictions. Case selection is model-specific. Grad-CAM uses class-logit gradients at the final 7 × 7 feature grid and normalizes each interpolated map separately. These overlays show qualitative model attribution. Tumor localization was not independently validated against expert annotations. Results are provisional because of unresolved dataset leakage.

## Fig. 5 · PCA followed by t-SNE

Two-dimensional t-SNE of the seed-123 ConvNeXt-Tiny and Swin-Tiny models' penultimate features for the 1,600 original test images. For each model, the 768-dimensional input to the final classifier was reduced to 50 principal components before t-SNE. The run used Barnes–Hut t-SNE with PCA initialization, perplexity 30, automatic learning rate, a maximum of 1,500 iterations, and random seed 123. Point color and shape indicate the true class. Black circles mark misclassifications. The embeddings were fitted separately and show exploratory feature structure. Clinical separability was not established. Results are provisional because of unresolved dataset leakage.

## Overleaf PNG paths

The LaTeX paths below are relative to the delivery folder. The manuscript can add panel letters when the figure set is complete.

```latex
\includegraphics[width=\linewidth]{Fig4_GradCAM/ConvNeXt_Tiny/fig4_gradcam_convnext_tiny_stage_c_seed123.png}
\includegraphics[width=\linewidth]{Fig4_GradCAM/Swin_Tiny/fig4_gradcam_swin_tiny_stage_c_seed123.png}
\includegraphics[width=\linewidth]{Fig5_PCA_tSNE/ConvNeXt_Tiny/fig5_tsne_convnext_tiny_stage_c_seed123.png}
\includegraphics[width=\linewidth]{Fig5_PCA_tSNE/Swin_Tiny/fig5_tsne_swin_tiny_stage_c_seed123.png}
```
