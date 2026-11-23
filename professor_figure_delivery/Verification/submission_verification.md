# Submission verification

| Model | Top-1 prediction match | Max absolute probability difference | Penultimate features | Grad-CAM cases |
| --- | ---: | ---: | ---: | ---: |
| ResNet50 | 100% | 0.0001755 | 512 | 5 |
| InceptionV3 | 100% | 0.0001233 | 512 | 5 |
| EfficientNetB0 | 100% | 2.315e-05 | 512 | 5 |
| DenseNet121 | 100% | 2.207e-05 | 512 | 5 |
| VGG16 | 100% | 4.264e-06 | 4,096 | 5 |
| VGG19 | 100% | 3.436e-06 | 4,096 | 5 |
| ConvNeXt-Tiny | 100% | 5.408e-06 | 768 | 5 |
| Swin-Tiny | 100% | 5.574e-06 | 768 | 5 |

Each row has a completed generator record for a strict checkpoint load, 1,600 manifest-ordered images, and a maximum absolute probability difference under `1e-3`. The two modern models use their previously verified Stage C figures. Each packaged PNG passed format inspection. All newly generated figures were visually reviewed. VGG19’s meningioma case `Te-aug-me_37.jpg` and pituitary case `Te-pi_10.jpg` have flat Grad-CAM maps, which are annotated in the figure. The historical VGG16 records describe their original checks.

No substitute weights or newly trained models were used. Figures from the original dataset split remain provisional.
