# Predictive Maintenance for Industrial Equipment

**Student:** GUDDETI CHANDRA SIDDHARTHA REDDY  
**Institute:** JEPPIAAR INSTITUTE OF TECHNOLOGY  
**Project:** Predictive Maintenance for Industrial Equipment

## 1. Project overview
This project uses industrial machine sensor measurements to predict whether equipment is likely to experience a machine failure. It demonstrates an end-to-end machine-learning workflow using the AI4I 2020 Predictive Maintenance dataset.

## 2. Dataset
- File: `ai4i2020.csv`
- Records: 10,000
- Target column: `Machine failure` (0 = no failure, 1 = failure)
- Model input features: Type, Air temperature [K], Process temperature [K], Rotational speed [rpm], Torque [Nm], and Tool wear [min].

The failure-mode indicator columns (TWF, HDF, PWF, OSF, RNF) are excluded from model inputs to reduce target leakage.

## 3. Project workflow
1. Load the dataset using Pandas.
2. Inspect the dataset and check its structure and data quality.
3. Select the sensor features and target column.
4. Preprocess the categorical `Type` feature using one-hot encoding.
5. Split the data into training and testing sets using a stratified 80:20 split.
6. Train a Random Forest classifier with 100 trees and class weighting.
7. Evaluate the model using accuracy, confusion matrix, precision, recall, F1-score, and cross-validation.
8. Review feature importance to understand which sensor inputs contribute most to predictions.
9. Save the complete preprocessing and trained model pipeline as `model.pkl`.
10. Load the saved pipeline in `predict.py` and predict the failure class for sample new-machine sensor data.

## 4. Model and reported evaluation
A scikit-learn Pipeline combines one-hot encoding and a Random Forest classifier.

Using the project's recorded 80:20 stratified train/test split:
- Test accuracy: **98.15%**
- Confusion matrix: `[[1917, 15], [22, 46]]`
- Failure-class precision: **0.75**
- Failure-class recall: **0.68**
- Failure-class F1-score: **0.71**

Accuracy alone can be misleading because failures are relatively rare. Review failure-class precision, recall, and F1-score as well.

## 5. Project files
```
predictive-maintainance/
├── ai4i2020.csv
├── main.py
├── predict.py
├── model.pkl
├── requirements.txt
├── Predictive_Maintenance_Final_Project_Report.pdf
├── Predictive_Maintenance_Project_Presentation.pptx
└── README.md
```

Note: `model.pkl` is generated locally when `main.py` runs successfully. It is not automatically uploaded to GitHub.

## 6. Installation and execution

### Step 1: Install Python
Install Python 3.10 or later.

### Step 2: Download the project
Download the repository ZIP from GitHub and extract it, or clone the repository:
```bash
git clone https://github.com/ChandraSiddharthaReddy/predictive-maintainance.git
cd predictive-maintainance
```

### Step 3: Install dependencies
Open a terminal in the project folder and run:
```bash
pip install -r requirements.txt
```

### Step 4: Train and evaluate the model
Run:
```bash
python main.py
```
The script checks and processes the data, trains and evaluates the model, displays feature importance and a sample prediction, and saves `model.pkl` in the project folder.

### Step 5: Predict for a sample new machine
After `model.pkl` has been created, run:
```bash
python predict.py
```
The prediction script loads the saved pipeline and prints either `Prediction: Machine Failure` or `Prediction: No Machine Failure` for the sample sensor values defined in `predict.py`.

Keep `ai4i2020.csv`, `main.py`, `predict.py`, and the generated `model.pkl` in the same project folder.

## 7. Tools and libraries
Python, Pandas, Matplotlib, Seaborn, Scikit-learn, and Joblib.

## 8. Limitations
This is an educational prototype evaluated on a synthetic benchmark dataset. It is not validated for safety-critical or real factory deployment. Real-world use would require site-specific data, monitoring, calibration, and expert validation.
