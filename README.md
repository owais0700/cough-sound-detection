# Cough Sound Detection

Exploring audio classification for cough sounds, starting with the feature-extraction step every audio ML project needs: **MFCCs (Mel-Frequency Cepstral Coefficients)**.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![Librosa](https://img.shields.io/badge/Librosa-Audio%20Analysis-1f77b4?style=flat-square)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-FF6F00?style=flat-square&logo=scikitlearn&logoColor=white)

## Overview

Raw audio is just a long list of amplitude values — a poor input for a classifier. MFCCs summarise the *shape* of the sound's frequency spectrum on the mel scale, which is designed to match how humans perceive pitch. The result is a compact set of numbers (typically 13–40 coefficients per short time frame) that a machine-learning model can learn from.

This repository contains the first stage of the project: a clean, reusable MFCC extraction module. It is an exploration of the approach, not a medical tool — nothing here diagnoses anything.

## Project structure

```
cough-sound-detection/
├── README.md
├── requirements.txt
├── .gitignore
└── src/
    └── mfcc_features.py
```

## How to run

Install dependencies:

```bash
pip install -r requirements.txt
```

Extract MFCC features from a `.wav` file:

```bash
python src/mfcc_features.py path/to/recording.wav
```

Choose how many coefficients to extract (default 13):

```bash
python src/mfcc_features.py path/to/recording.wav --n-mfcc 20
```

The script prints the MFCC matrix shape and per-coefficient mean/std — the summary statistics commonly fed into a classifier.

> If Librosa is not installed, the script explains how to install it instead of crashing with a traceback.

## How it works

1. **Load** the audio file at a fixed sample rate (16 kHz) so every recording is comparable
2. **Extract** MFCCs frame by frame with Librosa
3. **Summarise** each coefficient with its mean and standard deviation over time, giving one fixed-length feature vector per recording

## What I learned

- Why audio needs feature extraction before classification
- What the mel scale is and why it suits human-perceived sound
- How to turn variable-length recordings into fixed-length feature vectors

## Next steps

- Collect/label a small dataset of cough vs. non-cough sounds
- Train a baseline classifier (e.g. Random Forest or SVM) on the MFCC summaries
- Evaluate with precision/recall and a confusion matrix
- Explore delta and delta-delta MFCC features

## Author

**Raja Owais Khan** — final-year BSc Artificial Intelligence, IUST
[LinkedIn](https://www.linkedin.com/in/raja-owais-khan2005)
