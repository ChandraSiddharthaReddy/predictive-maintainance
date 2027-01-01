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
1. Load and inspect the dataset using Pandas.
2. Preprocess the categorical `Type` feature using one-hot encoding.
3. Split data using a stratified 80:20 train/test split.
4. Train a class-weighted Random Forest classifier.
5. Evaluate accuracy, confusion matrix, precision, recall, F1-score, and cross-validation.
6. Review feature importance.
7. Save the preprocessing and model pipeline as `model.pkl`.
8. Use `predict.py` for a command-line sample prediction.
9. Use `dashboard.py` for an interactive Streamlit dashboard.

## 4. Model and recorded evaluation
The scikit-learn Pipeline combines one-hot encoding and a Random Forest classifier.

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
├── dashboard.py
├── model.pkl
├── requirements.txt
├── Predictive_Maintenance_Final_Project_Report.pdf
├── Predictive_Maintenance_Project_Presentation.pptx
└── README.md
```

Note: `model.pkl` is generated locally when `main.py` runs successfully. It is not automatically uploaded to GitHub.

## 6. Installation and execution

### Step 1: Install Python
Install Python 3.10 or later, using a version supported by the installed packages.

### Step 2: Download the project
```bash
git clone https://github.com/ChandraSiddharthaReddy/predictive-maintainance.git
cd predictive-maintainance
```

### Step 3: Install dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Train and save the model
Make sure `ai4i2020.csv` is in the project folder, then run:
```bash
python main.py
``
This trains and evaluates the model and creates `model.pkl`.

### Step 5: Run the command-line prediction
```bash
python predict.py
``

### Step 6: Launch the Streamlit dashboard
After `model.pkl` exists, run:
```bash
streamlit run dashboard.py
``
Streamlit opens the dashboard in a browser. It includes a dataset overview, feature importance, and a form for entering sensor readings and viewing a model prediction.

## 7. Tools and libraries
Python, Pandas, Matplotlib, Seaborn, Scikit-learn, Joblib, and Streamlit.

## 8. Limitations
This is an educational prototype evaluated on a synthetic benchmark dataset. It is not validated for safety-critical or real factory deployment. Real-world use would require site-specific data, monitoring, calibration, and expert validation. Dashboard probabilities are model estimates, not guarantees.
