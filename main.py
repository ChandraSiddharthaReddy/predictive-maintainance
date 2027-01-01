from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# Load the dataset from the project folder.
DATA_PATH = Path(__file__).resolve().parent / "ai4i2020.csv"
if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}. Place ai4i2020.csv beside main.py."
    )

df = pd.read_csv(DATA_PATH)

print("FIRST 5 RECORDS")
print(df.head())

print("\nDATASET INFORMATION")
df.info()

print("\nDATASET SHAPE:", df.shape)
print("\nMISSING VALUES")
print(df.isnull().sum())
print("\nDUPLICATE RECORDS:", df.duplicated().sum())

df = df.drop_duplicates().copy()
df = df.dropna().copy()

# Visualize the target distribution.
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="Machine failure")
plt.title("Machine Failure Distribution")
plt.xlabel("Machine Failure (0 = No, 1 = Yes)")
plt.ylabel("Number of Records")
plt.tight_layout()
plt.show()

# Select sensor inputs. Failure-mode flags are deliberately excluded
# because they can reveal the target and cause target leakage.
feature_columns = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
target_column = "Machine failure"

X = df[feature_columns]
y = df[target_column]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

preprocessor = ColumnTransformer(
    transformers=[
        ("type", OneHotEncoder(handle_unknown="ignore"), ["Type"])
    ],
    remainder="passthrough",
)

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=100,
                random_state=42,
                class_weight="balanced",
            ),
        ),
    ]
)

print("\nTRAINING RECORDS:", len(X_train))
print("TESTING RECORDS:", len(X_test))

model.fit(X_train, y_train)

# Save the complete preprocessing + model pipeline for later predictions.
MODEL_PATH = Path(__file__).resolve().parent / "model.pkl"
joblib.dump(model, MODEL_PATH)
print(f"\nSaved trained model to: {MODEL_PATH}")

y_pred = model.predict(X_test)

print("\nMODEL EVALUATION")
print("Accuracy:", round(accuracy_score(y_test, y_pred) * 100, 2), "%")
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

# Cross-validation is performed on the training split only.
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(
    model, X_train, y_train, cv=cv, scoring="f1"
)
print("\nCROSS-VALIDATION F1 SCORES:", cv_scores)
print("AVERAGE F1 SCORE:", round(cv_scores.mean(), 4))
print("AVERAGE F1 PERCENTAGE:", round(cv_scores.mean() * 100, 2), "%")

# Display and plot feature importance.
feature_names = model.named_steps["preprocessor"].get_feature_names_out()
importances = model.named_steps["classifier"].feature_importances_
importance_df = pd.DataFrame(
    {"Feature": feature_names, "Importance": importances}
).sort_values("Importance", ascending=False)

print("\nFEATURE IMPORTANCE")
print(importance_df.to_string(index=False))

plt.figure(figsize=(9, 5))
plt.barh(importance_df["Feature"], importance_df["Importance"])
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.title("Random Forest Feature Importance")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()

# Demonstration prediction for a sample machine profile.
new_machine = pd.DataFrame(
    {
        "Type": ["M"],
        "Air temperature [K]": [300.0],
        "Process temperature [K]": [310.0],
        "Rotational speed [rpm]": [1500],
        "Torque [Nm]": [45.0],
        "Tool wear [min]": [100],
    }
)

prediction = model.predict(new_machine)[0]
print("\nSAMPLE MACHINE PREDICTION")
print("Machine Failure" if prediction == 1 else "No Machine Failure")
