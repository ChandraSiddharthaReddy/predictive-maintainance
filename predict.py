import joblib
import pandas as pd
from pathlib import Path

# Load the saved preprocessing and prediction pipeline
model_path = Path(__file__).resolve().parent / "model.pkl"
model = joblib.load(model_path)

# Sample new machine data
new_machine = pd.DataFrame([{
    "Type": "M",
    "Air temperature [K]": 298.1,
    "Process temperature [K]": 308.6,
    "Rotational speed [rpm]": 1551,
    "Torque [Nm]": 42.8,
    "Tool wear [min]": 0
}])

# Predict machine failure
prediction = model.predict(new_machine)

if prediction[0] == 1:
    print("Prediction: Machine Failure")
else:
    print("Prediction: No Machine Failure")
