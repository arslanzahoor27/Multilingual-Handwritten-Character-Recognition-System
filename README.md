# Multilingual Handwritten Character Recognition System

Recognize handwritten **digits (0-9)**, **English letters (A-Z)** and **40 Urdu characters** with three Convolutional Neural Networks, served through a real-time drawing web app.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red)
![Domain](https://img.shields.io/badge/Domain-Computer%20Vision%20%7C%20OCR-green)

> Semester project for **Artificial Intelligence (CMPC-403L)**, BS AI (Section B), University of Rasul, Mandi Bahauddin.
> Author: **Muhammad Arslan** (Roll No: 25031504-052) | Supervisor: **Mam Qamer Un Nisa**

---

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [Results](#results)
- [Datasets](#datasets)
- [Methodology](#methodology)
- [The Urdu Dots (Nuqtay) Challenge](#the-urdu-dots-nuqtay-challenge)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Application Screenshots](#application-screenshots)
- [Limitations and Future Work](#limitations-and-future-work)
- [Technologies Used](#technologies-used)
- [Acknowledgements](#acknowledgements)

---

## Overview

Most handwriting recognition demos stop at English digits and fail on real drawings. This project builds one system that reads three scripts and keeps working on live canvas input.

- **Domain:** Artificial Intelligence, Deep Learning, Computer Vision, Optical Character Recognition (OCR)
- **Task:** multi-class image classification of a single isolated handwritten character
- **Models:** one CNN per script (digits, English letters, Urdu characters)
- **Interface:** Streamlit app with a drawing pad, image upload and confidence display

## Key Features

- Three CNN models with a complete ML workflow: EDA, cleaning, preprocessing, augmentation, training, evaluation and saving.
- **One shared `preprocessing.py`** used by both the notebook and the app, which avoids train/serve skew.
- Data quality fixes found during EDA (incomplete EMNIST test split, mismatching Urdu class names, duplicate images between splits).
- Special handling for **Urdu dots (nuqtay)**: 48 x 48 input, area resampling, thickening augmentation.
- **Input rejection:** the app refuses drawings with more than one character or with confidence below 40%.
- Interactive app with animated confidence ring, top-3 matches, probability charts, preprocessing view, model performance and session analytics.

## Results

| Model | Dataset | Classes | Input | Parameters | Epochs | Test Accuracy | Macro F1 |
|-------|---------|:-------:|:-----:|-----------:|:------:|:-------------:|:--------:|
| Digits | MNIST | 10 | 28 x 28 | 468,394 | 18 | **99.41%** | 0.9941 |
| English letters | EMNIST Letters | 26 | 28 x 28 | 589,626 | 23 | **94.89%** | 0.9499 |
| Urdu characters | UHaT | 40 | 48 x 48 | 1,477,960 | 27 | **98.56%** | 0.9857 |

- Simulated hand-drawn canvas accuracy: digits **0.990**, Urdu **0.986**, which is close to test accuracy.
- The main confusions in the English model are **I vs L** and **G vs Q**.

## Datasets

| Model | Dataset | Total images | Train | Validation | Test |
|-------|---------|-------------:|------:|-----------:|-----:|
| Digits | MNIST | 70,000 | 54,000 | 6,000 | 10,000 |
| English | EMNIST Letters | 103,600 | 72,520 | 15,540 | 15,540 |
| Urdu | UHaT | 32,751 | 23,692 | 4,182 | 4,877 |

MNIST and EMNIST are loaded with TensorFlow Datasets. The UHaT Urdu dataset must be downloaded separately and its folder path set in the notebook.

**Issues found and fixed during EDA**

- The official EMNIST test split only contained labels 1 to 19 (letters T to Z missing). Train and test were merged and re-split with a stratified 70 / 15 / 15 split.
- Some UHaT folders had different names in train and test (for example `hamza` vs `Hamza`). Names were canonicalized and the class order is saved in each model's `_meta.json`.
- Duplicate images between train and test were removed (MD5 hashing) to prevent data leakage.

## Methodology

1. **Explore** the data (class balance, samples, pixel statistics).
2. **Clean** (labels, orientation, duplicates).
3. **Preprocess** with the shared module: ink extraction with auto-invert, normalization, tight crop, area resampling, centering in a square frame.
4. **Augment** training images: small shifts, rotations, zoom and random stroke thickening (no flips).
5. **Train** a CNN: Conv-BatchNorm-ReLU (x2) blocks, MaxPool, Dropout, Flatten, Dense, Softmax.
6. **Evaluate** with accuracy, macro F1, classification report and confusion matrix.
7. **Simulate canvas input** to check real-world behavior.
8. **Save** `.keras` models with `_meta.json` files and load them in the app.

**Training setup:** Adam (lr 0.001), sparse categorical cross-entropy, EarlyStopping (patience 4, best weights restored), ReduceLROnPlateau (factor 0.5, patience 2), class weights for Urdu, seed 42.

## The Urdu Dots (Nuqtay) Challenge

Many Urdu letters share the same body and differ only by dots. In the first version, the dots were lost on the drawing canvas.

**Causes:** a roughly 300 px drawing was shrunk to 28 x 28, so dots became a blur and merged with the letter; the old app also dilated the ink and used bilinear resizing; and its preprocessing differed from training.

**Solution:**

- 48 x 48 input so each dot keeps its own pixels
- Area (box) resampling instead of blurring interpolation
- Removed the dilation step that merged dots into the body
- Thickening augmentation for different pen widths
- Flatten (instead of global average pooling) to keep the position of dots
- One shared preprocessing module and class lists read from `_meta.json`

> Note: UHaT images are natively 28 x 28, so upscaling to 48 x 48 does not add detail to the training images. The benefit is on the input side, where the app delivers canvas drawings at the resolution the model was trained on.

## Project Structure

```
.
├── Multilingual_Handwritten_Character_Recognition.ipynb   # Full workflow for all three models
├── preprocessing.py                                       # Shared preprocessing (training + app)
├── app.py                                                 # Streamlit application
├── requirements.txt                                       # Python dependencies
├── models/
│   ├── mnist_model.keras
│   ├── mnist_model_meta.json
│   ├── emnist_letters_model.keras
│   ├── emnist_letters_model_meta.json
│   ├── urdu_characters_model.keras
│   └── urdu_characters_model_meta.json
└── README.md
```

## Installation

```bash
git clone https://github.com/arslanzahoor27/Multilingual-Handwritten-Character-Recognition-System.git
cd Multilingual-Handwritten-Character-Recognition-System

python -m venv venv
# Windows
venv\Scripts\activate
# Linux / macOS
source venv/bin/activate

pip install -r requirements.txt
```

Main dependencies: `tensorflow`, `tensorflow-datasets`, `numpy`, `pandas`, `scikit-learn`, `scipy`, `pillow`, `matplotlib`, `streamlit`, `streamlit-drawable-canvas`, `altair`.

## Usage

**Run the app** (the `models/` folder must contain the three `.keras` files and their `_meta.json` files):

```bash
streamlit run app.py
```

1. Choose a model: Digits, English or Urdu.
2. Draw one character on the pad (or upload an image).
3. Click **Run Recognition** to see the prediction, confidence and top matches.

**Retrain the models:** open the notebook, set the UHaT dataset path, and run all cells. It regenerates `preprocessing.py`, the models and the `_meta.json` files in `models/`.

## Application Screenshots

Add your screenshots to an `images/` folder and update the file names below.

| Digits | English | Urdu |
|:------:|:-------:|:----:|
| ![Digits](images/digit.png) | ![English](images/english.png) | ![Urdu](images/urdu.png) |

## Limitations and Future Work

**Limitations**

- Only single isolated characters are supported (no words or sentences).
- English upper and lower case share one class, and similar letters (I/L, G/Q) are sometimes confused.
- Urdu letters that differ only by dot count need clearly drawn dots.
- Models were trained on CPU, so their size is moderate.

**Future work**

- Character segmentation to read words and lines
- Higher-resolution Urdu data and deeper architectures (for example ResNet)
- Separate upper and lower case in the English model
- TensorFlow Lite export for mobile use

## Technologies Used

Python, TensorFlow / Keras, TensorFlow Datasets, NumPy, Pandas, Scikit-learn, SciPy, Pillow, Matplotlib, Streamlit, streamlit-drawable-canvas, Altair, Jupyter Notebook.

## Acknowledgements

- MNIST: LeCun et al. (1998)
- EMNIST: Cohen et al. (2017)
- UHaT: Urdu handwritten character dataset
- Supervisor: Mam Qamer Un Nisa, University of Rasul, Mandi Bahauddin
