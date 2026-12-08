# Plant Disease Classification from Leaf Images

Classifying 8 tomato and potato leaf conditions from images: two classical computer-vision baselines built on handcrafted features against a fine-tuned MobileNetV2, all evaluated on the same held-out split, followed by an out-of-distribution test on real field photographs.

Course project for DSAI 413 Multimedia Analytics (Fall 2026), team of four.

- Executed notebook: [`notebooks/plant_disease_classification.ipynb`](notebooks/plant_disease_classification.ipynb)
- Final report: [`reports/Plant_Disease_Final_Report.pdf`](reports/Plant_Disease_Final_Report.pdf)

## What the project does

Leaf disease diagnosis as an 8-class image classification problem (2 healthy classes, 6 diseases) over tomato and potato leaves. The pipeline covers the full path from data preparation to a working single-image demo:

1. **Leakage-free data preparation** - 8-class PlantVillage subset, exact-duplicate filtering before splitting, stratified 70/15/15 split, class imbalance handled with balanced class weights.
2. **Classical baselines** - a 191-dimensional handcrafted descriptor (HSV colour histograms, LBP/GLCM texture, HOG shape) feeding a Random Forest and an RBF-SVM.
3. **Deep model** - MobileNetV2 pretrained on ImageNet, two-stage training (frozen head, then top-block fine-tuning).
4. **Explainability and error analysis** - Grad-CAM and LIME on correct and misclassified test images.
5. **Generalisation check** - the same model on synthetically shifted images and on real PlantDoc field photos, plus an interactive single-image inference + Grad-CAM demo cell.

## Dataset

**PlantVillage**, downloaded automatically through `tensorflow_datasets` (`tfds.load("plant_village")`), so no manual download or API key is needed. Fourteen exact duplicate images are removed by MD5 hash before splitting.

Subset used: 8 classes, majority classes capped at 400 images.

| Class | Raw PlantVillage | Images used |
| --- | ---: | ---: |
| Tomato: Healthy | 1,591 | 400 |
| Tomato: Early Blight | 1,000 | 400 |
| Tomato: Late Blight | 1,908 | 400 |
| Tomato: Leaf Mold | 952 | 400 |
| Tomato: Septoria Spot | 1,771 | 400 |
| Tomato: Mosaic Virus | 373 | 373 |
| Potato: Early Blight | 1,000 | 400 |
| Potato: Healthy | 152 | 152 |
| **Total** | | **2,925** |

Split, stratified with `SEED = 42`: **2,047 train / 439 validation / 439 test**. All images are 224 x 224.

Out-of-distribution sets:

- **Synthetic domain shift** - the 439 test images with background replacement, lighting change and blur applied (439 images).
- **PlantDoc field photos** - 140 real field photographs across 7 classes that overlap the 8 above, cloned from [`pratikkayal/PlantDoc-Dataset`](https://github.com/pratikkayal/PlantDoc-Dataset) inside the notebook.

## Approach

### Handcrafted features (191 dimensions)

- **Colour (32)** - normalised 16-bin hue, 8-bin saturation, 8-bin value histograms.
- **Texture (15)** - uniform LBP (`P=8, R=1`, 10-bin histogram) plus five GLCM properties (contrast, dissimilarity, homogeneity, energy, correlation).
- **Shape (144)** - HOG on a 64 x 64 grayscale image (16 x 16 cells, 2 x 2 blocks, 4 orientations).

`StandardScaler` is fitted on the training split only. Classifiers: **Random Forest (200 trees)** and **SVC with an RBF kernel**, both with `class_weight="balanced"`.

### MobileNetV2 transfer learning

ImageNet weights, `include_top=False`, head `GlobalAveragePooling2D -> Dropout(0.3) -> Dense(8, softmax)`.

- **Stage 1** - backbone frozen, 8 epochs, Adam at `1e-3` (10,248 trainable parameters).
- **Stage 2** - top 30 layers unfrozen with `BatchNormalization` kept frozen (19 backbone layers actually trainable), 8 epochs, Adam at `1e-4`.

2,268,232 parameters in total. The best checkpoint by validation accuracy is kept. Light augmentation (flips, rotation, zoom) is applied to the training split only, and balanced class weights are passed to all three models.

### Explainability

**Grad-CAM** on the final 7 x 7 convolutional feature map (`out_relu`) and **LIME** superpixel explanations, applied to 8 test images (4 correct, 4 misclassified) and read panel by panel in the notebook. The honest reading there: on some clearly diseased leaves the heatmap does sit on the blighted tissue, but on most misclassified images it is diffuse or falls on the plain laboratory background rather than the lesion. That is what motivates the generalisation test below.

## Results

### Held-out test set (439 images, 8 classes)

| Model | Features | Accuracy | Macro precision | Macro recall | Macro F1 | Train time (s) | Inference (ms/img) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Random Forest | HSV + LBP + GLCM + HOG | 0.8952 | 0.9066 | 0.8975 | 0.8985 | 4.1 | 0.153 |
| RBF-SVM | HSV + LBP + GLCM + HOG | 0.9021 | 0.9043 | 0.9071 | 0.9045 | 3.1 | 0.467 |
| MobileNetV2 (fine-tuned) | ImageNet transfer | 0.9317 | 0.9308 | 0.9375 | 0.9325 | 590.9 | 18.07 |

The deep model is the most accurate, at roughly 130x the training cost of the Random Forest and about 120x its inference latency. The SVM closes most of the gap for 3.1 s of training.

### ROC-AUC and 5-fold cross-validation

| Model | Test macro OvR ROC-AUC | 5-fold CV accuracy | 5-fold CV macro AUC |
| --- | ---: | ---: | ---: |
| Random Forest | 0.9906 | 0.9111 +/- 0.0063 | 0.9931 +/- 0.0010 |
| RBF-SVM | 0.9920 | 0.9188 +/- 0.0108 | 0.9933 +/- 0.0012 |
| MobileNetV2 | 0.9961 | 0.9027 +/- 0.0248 | 0.9937 +/- 0.0014 |

Cross-validation runs on the pooled train + validation images (85% of the data). To keep the run inside a Colab session, each CNN fold uses a reduced budget (3 frozen-backbone epochs + 2 fine-tuning epochs), so its CV mean is a slightly pessimistic stability estimate and is reported next to the single-split test score rather than replacing it.

### Generalisation to shifted and field images

| Evaluation set | Images | Accuracy | Macro F1 | Change vs lab |
| --- | ---: | ---: | ---: | ---: |
| PlantVillage test (in-distribution) | 439 | 0.9317 | 0.9325 | 0.0000 |
| Synthetic shift (background + lighting + blur) | 439 | 0.4692 | 0.4719 | -0.4624 |
| PlantDoc field photos (real OOD) | 140 | 0.2929 | 0.2055 | -0.6388 |

Laboratory accuracy does not survive the shift: 93.2% on PlantVillage test images, 46.9% once background, lighting and blur change, 29.3% on real field photographs. The notebook reads this as the main finding of the project - the network is fitted to the PlantVillage capture protocol rather than to disease pathology in general - and the report draws the same conclusion.

### Note on the report

`reports/Plant_Disease_Final_Report.pdf` was written from an earlier run of the same notebook. Its MobileNetV2 test accuracy is 93.62% (macro F1 0.9397) and its OOD figures are 47.84% and 24.29%; the tables above come from the run saved in `notebooks/`. The classical-model numbers and the ROC-AUC / cross-validation numbers are identical in both.

## Repository structure

```
.
├── README.md
├── notebooks/
│   └── plant_disease_classification.ipynb   # executed, text outputs kept
└── reports/
    └── Plant_Disease_Final_Report.pdf
```

No dataset files and no model weights are included. PlantVillage is downloaded by the notebook, PlantDoc is cloned by the notebook, and the trained model is rebuilt by running it.

## How to run

The notebook was developed and executed on Google Colab with a T4 GPU. A full run takes roughly 10.5 minutes of MobileNetV2 training plus the classical baselines, the OOD evaluation and the 5-fold CNN cross-validation (about 16 minutes).

1. Open `notebooks/plant_disease_classification.ipynb` in Colab (or any environment with a GPU and Python 3.13).
2. Run the cells top to bottom. Cell 2 installs `lime` and `importlib_resources` and sets the seed; cell 4 downloads PlantVillage through `tensorflow_datasets` on first run.
3. Everything the run produces (figures, comparison CSVs, the Keras checkpoint) is written to `/content/plant_disease_outputs`.
4. The last code cell is an interactive demo: point `UPLOAD_YOUR_OWN_IMAGE` at an image path and it prints the predicted class with top-3 probabilities and saves a Grad-CAM overlay.

Main dependencies: `tensorflow` / `keras`, `tensorflow-datasets`, `scikit-learn`, `scikit-image`, `opencv-python`, `numpy`, `pandas`, `matplotlib`, `seaborn`, `Pillow`, `lime`.

Image outputs were stripped from the committed notebook to keep the repository light; all text outputs, printed metrics and the final tables are kept as they were produced.
