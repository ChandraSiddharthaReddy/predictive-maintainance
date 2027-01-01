from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "ai4i2020.csv"
MODEL_PATH = BASE_DIR / "model.pkl"

st.set_page_config(
    page_title="Predictive Maintenance Dashboard",
    page_icon="🏭",
    layout="wide",
)

st.title("🏭 Predictive Maintenance Dashboard")
st.caption("Explore machine data and estimate failure risk using the trained Random Forest pipeline.")

if not MODEL_PATH.exists():
    st.error("Model file not found. First run: python main.py")
    st.stop()

try:
    model = joblib.load(MODEL_PATH)
except Exception as exc:
    st.error(f"Could not load model.pkl: {exc}")
    st.stop()

df = None
if DATA_PATH.exists():
    try:
        df = pd.read_csv(DATA_PATH)
    except Exception as exc:
        st.warning(f"Dataset could not be loaded: {exc}")
else:
    st.info("Dataset file ai4i2020.csv was not found. Prediction is still available.")

tab_overview, tab_predict, tab_about = st.tabs(
    ["Dataset overview", "Predict machine failure", "About"]
)

with tab_overview:
    st.subheader("Dataset overview")
    if df is None:
        st.write("Add ai4i2020.csv beside dashboard.py to view dataset summaries.")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Total records", f"{len(df):,}")
        c2.metric("Total columns", len(df.columns))
        c3.metric("Missing values", int(df.isna().sum().sum()))

        if "Machine failure" in df.columns:
            counts = (
                df["Machine failure"]
                .map({0: "No failure", 1: "Failure"})
                .fillna("Other")
                .value_counts()
            )
            st.write("### Machine failure distribution")
            st.bar_chart(counts)

        st.write("### Sensor data preview")
        st.dataframe(df.head(100), use_container_width=True)

    st.write("### Model feature importance")
    try:
        preprocessor = model.named_steps["preprocessor"]
        classifier = model.named_steps["classifier"]
        names = preprocessor.get_feature_names_out()
        importance = pd.DataFrame(
            {"Feature": names, "Importance": classifier.feature_importances_}
        ).sort_values("Importance", ascending=False)
        st.bar_chart(importance.set_index("Feature"))
        st.dataframe(importance, hide_index=True, use_container_width=True)
    except Exception as exc:
        st.warning(f"Feature importance is unavailable: {exc}")

with tab_predict:
    st.subheader("Enter machine sensor readings")
    st.write("Enter values from the machine's sensor records. The result is a model estimate, not a guarantee.")

    with st.form("machine_prediction_form"):
        left, right = st.columns(2)
        with left:
            machine_type = st.selectbox("Machine type", ["L", "M", "H"], index=1)
            air_temp = st.number_input("Air temperature (K)", min_value=250.0, max_value=350.0, value=298.1, step=0.1)
            process_temp = st.number_input("Process temperature (K)", min_value=250.0, max_value=400.0, value=308.6, step=0.1)
        with right:
            rotational_speed = st.number_input("Rotational speed (rpm)", min_value=0, max_value=10000, value=1551, step=1)
            torque = st.number_input("Torque (Nm)", min_value=0.0, max_value=200.0, value=42.8, step=0.1)
            tool_wear = st.number_input("Tool wear (min)", min_value=0, max_value=1000, value=0, step=1)

        submitted = st.form_submit_button("Predict machine failure", type="primary")

    if submitted:
        sample = pd.DataFrame([{
            "Type": machine_type,
            "Air temperature [K]": air_temp,
            "Process temperature [K]": process_temp,
            "Rotational speed [rpm]": rotational_speed,
            "Torque [Nm]": torque,
            "Tool wear [min]": tool_wear,
        }])
        try:
            prediction = int(model.predict(sample)[0])
            probabilities = model.predict_proba(sample)[0]
            classes = list(model.classes_)
            failure_probability = float(probabilities[classes.index(1)]) if 1 in classes else 0.0

            if prediction == 1:
                st.error("Prediction: Machine Failure")
            else:
                st.success("Prediction: No Machine Failure")

            st.metric("Estimated failure probability", f"{failure_probability:.1%}")
            st.progress(failure_probability)
            st.caption("This probability is a model estimate based on the training dataset. It is not a confirmed diagnosis of machine condition.")
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")

with tab_about:
    st.subheader("About this project")
    st.write(
        "This educational project uses a scikit-learn Pipeline with one-hot encoding "
        "and a Random Forest classifier trained on the AI4I 2020 Predictive Maintenance dataset."
    )
    st.warning(
        "This prototype is not validated for real factory operations or safety-critical decisions. "
        "Use qualified maintenance procedures and expert review for real equipment."
    )
