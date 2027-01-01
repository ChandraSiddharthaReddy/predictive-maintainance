# Predictive Maintenance for Industrial Equipment

**Student:** GUDDETI CHANDRA SIDDHARTHA REDDY  
**Institute:** JEPPIAAR INSTITUTE OF TECHNOLOGY  
**Project:** Predictive Maintenance for Industrial Equipment

## Overview
This project uses machine sensor measurements to predict whether industrial equipment is likely to experience a machine failure. It demonstrates a machine-learning workflow using the AI4I 2020 Predictive Maintenance dataset.

## Dataset
- File: `ai4i2020.csv`
- Records: 10,000
- Target: `Machine failure` (0 = no failure, 1 = failure)
- Input features: Type, air temperature, process temperature, rotational speed, torque, and tool wear.

The failure-mode indicator columns (TWF, HDF, PWF, OSF, RNF) are excluded from the model inputs to reduce target leakage.

## Model
A scikit-learn Pipeline performs one-hot encoding of the machine Type and trains a Random Forest classifier with 100 trees and class weighting.

## Reported evaluation
Using the project's recorded 80:20 stratified train/test split:
- Test accuracy: **98.15%**
- Confusion matrix: `[[1917, 15], [22, 46]]`
- Failure-class precision: **0.75**
- Failure-class recall: **0.68**
- Failure-class F1-score: **0.71**

Accuracy alone can be misleading because failures are relatively rare. Review the failure-class precision, recall, and F1-score as well.

## Project structure
```
predictive-maintainance/
├── ai4i2020.csv
├── main.py
├── requirements.txt
└── README.md
```

## Setup and run
1. Install Python 3.10 or later.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Keep `ai4i2020.csv` in the same folder as `main.py`.
4. Run:
   ```bash
   python main.py
   ```

The script prints data checks, model evaluation, cross-validation results, feature importance, and a sample prediction.

## Limitations
This is an educational prototype evaluated on a synthetic benchmark dataset. It is not validated for safety-critical or real factory deployment. Real-world use would require site-specific data, monitoring, calibration, and expert validation.

## Tools
Python, Pandas, Matplotlib, Seaborn, and Scikit-learn.
