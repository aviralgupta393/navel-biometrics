# Navel Biometrics — Baby Identification

A deep learning proof-of-concept that identifies newborn babies from navel (umbilicus) images.
An **EfficientNetB0** model is fine-tuned with two-phase transfer learning on a small dataset
of 70 images across 6 individuals.

## Demo

Open the Colab notebook, run all cells, and click the button:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aviralgupta393/navel-biometrics/blob/main/demo.ipynb)

The demo shows a random navel image and the model's predicted baby name with a confidence chart.

## Dataset

| Baby | Age | Images |
|------|-----|--------|
| Ishaan | 25 days | 28 |
| Advaith | 5 yrs | 17 |
| Aditya | 3 yrs | 13 |
| Ira | 4 yrs | 9 |
| Mrutul Kritik | 8 yrs | 2 |
| Sakthibalan | 1.5 yrs | 1 |

**Total: 70 images, 6 classes.** The class imbalance is handled via weighted random
sampling during training and class-weighted cross-entropy loss.

## Model

- **Architecture:** EfficientNetB0 pre-trained on ImageNet
- **Training:** Two-phase transfer learning
  - Phase 1 (15 epochs): backbone frozen, head trained with lr=1e-3
  - Phase 2 (15 epochs): full network fine-tuned with lr=1e-4 + cosine annealing
- **Augmentation:** flips, rotation (±30°), color jitter, affine, random crop

## Setup & Training

```bash
# Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate

pip install -r requirements.txt

# Train (splits data automatically)
python3 train.py --prepare_splits

# Evaluate (confusion matrix + per-class accuracy)
python3 evaluate.py
```

## Project Structure

```
navel-biometrics/
├── data/                  # navel images, one subfolder per baby
├── model/                 # saved model checkpoint + plots (after training)
├── train.py               # EfficientNetB0 two-phase training
├── evaluate.py            # confusion matrix + repeated-split evaluation
├── demo.ipynb             # interactive Colab demo
└── requirements.txt
```

## Results

### Training Curves
![Training Curves](model/training_curves.png)

### Confusion Matrix
![Confusion Matrix](model/confusion_matrix.png)

## Limitations

This is a proof-of-concept with a very small and imbalanced dataset.
Two classes have fewer than 3 images, making reliable evaluation impossible for them.
Results should not be interpreted as production-ready biometric identification.

## Background

The navel (umbilicus) has been studied as a potential biometric identifier due to its
unique morphology. This project explores that idea using modern transfer learning on
a small private dataset.
