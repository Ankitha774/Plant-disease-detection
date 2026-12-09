
# Plant Disease Classification using ConvNeXt-Tiny

## Dataset

This project uses the **PlantVillage dataset**, obtained from Kaggle. It consists of labelled images of healthy and diseased plant leaves and is used for developing image-based plant disease classification models.

- **Source:** [PlantVillage – Kaggle](https://www.kaggle.com/datasets/moazeldsokyx/plantvillage)
- **Crops:** Pepper, Potato and Tomato
- **Number of classes:** 15

### Dataset Preparation

Images belonging to the selected 15 classes were used in this project.

The resulting dataset was organised into the following splits:

| Split | Images |
|---|---:|
| Training | 16,497 |
| Validation | 2,067 |
| Testing | 2,060 |
| **Total** | **20,624** |

A total of 14 duplicate images were excluded during data cleaning using image hashing.

## Model Training

- **Architecture:** ConvNeXt-Tiny
- **Pretrained model:** `convnext_tiny.fb_in22k_ft_in1k`
- **Framework:** PyTorch
- **Hardware:** NVIDIA GeForce GTX 1650 Ti (4 GB VRAM)
- **Model library:** timm
- **Number of classes:** 15

The pretrained ConvNeXt-Tiny model was fine-tuned on the PlantVillage dataset for multiclass plant disease classification.

## Model Evaluation

The best checkpoint was selected based on validation accuracy.

| Metric | Result |
|---|---:|
| Best validation accuracy | 99.81% |
| Test accuracy | 99.95% |
| Correct predictions | 2,059 |
| Incorrect predictions | 1 |

### Visualizations

**Training and Validation Loss**

![Loss Curve](results/loss_curve.png)

**Training and Validation Accuracy**

![Accuracy Curve](results/accuracy_curve.png)

**Confusion Matrix**

![Confusion Matrix](results/confusion_matrix.png)

## Model Interpretability – Grad-CAM

Grad-CAM (Gradient-weighted Class Activation Mapping) was used to visualise the image regions that contributed to the model's predictions.

### Misclassification Analysis

One test image belonging to the Tomato Spider Mites class was incorrectly classified as Tomato Late Blight.

- **Actual class:** Tomato Spider Mites
- **Predicted class:** Tomato Late Blight
- **Prediction confidence:** 85.676%
- **Second prediction:** Tomato Spider Mites (3.984%)

Grad-CAM was applied to investigate the model's attention on this misclassified image.

![Grad-CAM Analysis](results/gradcam_misclassified.png)

## Repository Structure

```text
Plant-disease-detection/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── plant_disease_convnext.py
├── gradcam_analysis.py
├── inspect_prediction.py
│
└── results/
    ├── accuracy_curve.png
    ├── loss_curve.png
    ├── confusion_matrix.png
    ├── class_distribution_cleaned.csv
    ├── class_distribution_cleaned.png
    ├── classification_report.txt
    ├── gradcam_misclassified.png
    └── training_history.csv
```

## Installation

Create and activate a Python environment, then install the dependencies:

```bash
pip install -r requirements.txt
```

Download the dataset separately from the [Kaggle dataset page](https://www.kaggle.com/datasets/moazeldsokyx/plantvillage).


