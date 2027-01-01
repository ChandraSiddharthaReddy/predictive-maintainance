import pandas as pd

# Load industrial machine dataset
df = pd.read_csv("dataset/ai4i2020.csv")

# Display first 5 records
print("FIRST 5 RECORDS:")
print(df.head())

# Display dataset information
print("\nDATASET INFORMATION:")
print(df.info())

# Display dataset shape
print("\nDATASET SHAPE:")
print(df.shape)

# Display column names
print("\nCOLUMN NAMES:")
print(df.columns.tolist())
# STEP 5: DATA CLEANING

print("\n--- DATA CLEANING ---")

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Check duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())

# Remove duplicate records
df = df.drop_duplicates()

# Check dataset shape after cleaning
print("\nDataset Shape After Cleaning:")
print(df.shape)

# Final dataset information
print("\nData Cleaning Completed!")
# STEP 6: DATA VISUALIZATION

import matplotlib.pyplot as plt
import seaborn as sns

# Machine failure count
plt.figure(figsize=(6, 4))

sns.countplot(data=df, x="Machine failure")

plt.title("Machine Failure Distribution")
plt.xlabel("Machine Failure (0 = No, 1 = Yes)")
plt.ylabel("Number of Machines")

plt.show()

# Temperature distribution
plt.figure(figsize=(8, 5))

sns.histplot(df["Air temperature [K]"], bins=30)

plt.title("Air Temperature Distribution")
plt.xlabel("Air Temperature (Kelvin)")
plt.ylabel("Frequency")

plt.show()

print("Data Visualization Completed!")
# STEP 7: FEATURE SELECTION

# Select input features
X = df[
    [
        "Type",
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]"
    ]
]

# Select target column
y = df["Machine failure"]

print("Input Features:")
print(X.head())

print("\nTarget Values:")
print(y.head())

print("\nFeature Selection Completed!")
# STEP 8: MODEL BUILDING

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

# Divide dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Convert categorical Type column into numerical values
preprocessor = ColumnTransformer(
    transformers=[
        ("type", OneHotEncoder(handle_unknown="ignore"), ["Type"])
    ],
    remainder="passthrough"
)

# Create Random Forest model
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight="balanced"
    ))
])

print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("Random Forest Model Created Successfully!")
# STEP 9: MODEL TRAINING

print("Model Training Started...")

model.fit(X_train, y_train)

print("Model Training Completed Successfully!")
# STEP 10: MODEL TESTING

from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.metrics import classification_report

# Predict machine failures
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nMODEL TESTING RESULTS")
print("---------------------")

print("Model Accuracy:", round(accuracy * 100, 2), "%")

# Confusion Matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
import pandas as pd
import matplotlib.pyplot as plt

feature_names = model.named_steps["preprocessor"].get_feature_names_out()

importance = model.named_steps["classifier"].feature_importances_

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\nFEATURE IMPORTANCE:")
print(importance_df)

plt.figure(figsize=(10, 5))
plt.barh(
    importance_df["Feature"],
    importance_df["Importance"]
)
plt.xlabel("Importance")
plt.ylabel("Features")
plt.title("Machine Failure - Feature Importance")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()

print("Feature Importance Completed!")
new_machine = pd.DataFrame({
    "Type": ["M"],
    "Air temperature [K]": [300.0],
    "Process temperature [K]": [310.0],
    "Rotational speed [rpm]": [1500],
    "Torque [Nm]": [45.0],
    "Tool wear [min]": [100]
})

prediction = model.predict(new_machine)

print("\nNEW MACHINE PREDICTION")
print("----------------------")

if prediction[0] == 1:
    print("Prediction: Machine Failure")
else:
    print("Prediction: No Machine Failure")
    from sklearn.model_selection import StratifiedKFold, cross_val_score

print("\nCROSS-VALIDATION RESULTS")
print("------------------------")

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

cv_scores = cross_val_score(
    model,
    X_train,
    y_train,
    cv=cv,
    scoring="f1"
)

print("Individual F1 Scores:", cv_scores)
print("Average F1 Score:", round(cv_scores.mean(), 4))
print("Average F1 Percentage:", round(cv_scores.mean() * 100, 2), "%")

print("Cross-Validation Completed!")