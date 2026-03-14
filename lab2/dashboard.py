
import streamlit as st
import pandas as pd
import numpy as np
import mlflow.pyfunc
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import load_breast_cancer

st.set_page_config(page_title="Breast Cancer Diagnosis", layout="wide")
st.title("🔬 Breast Cancer Diagnosis Predictor")
st.markdown("Predict whether a tumor is **Malignant** or **Benign** using a trained MLflow model.")

# Load model
@st.cache_resource
def load_model():
    return mlflow.pyfunc.load_model("models:/breast_cancer_classifier/production")

@st.cache_data
def load_data():
    cancer = load_breast_cancer(as_frame=True)
    data = cancer.frame
    data["target"] = 1 - data["target"]
    data.rename(columns=lambda x: x.replace(" ", "_"), inplace=True)
    return data, cancer.feature_names

try:
    model = load_model()
    data, feature_names = load_data()

    scaler = StandardScaler()
    X = data.drop("target", axis=1)
    scaler.fit(X)

    st.sidebar.header("Input Features")
    st.sidebar.markdown("Adjust the sliders to enter patient data:")

    input_data = {}
    for col in X.columns:
        min_val = float(X[col].min())
        max_val = float(X[col].max())
        mean_val = float(X[col].mean())
        input_data[col] = st.sidebar.slider(col, min_val, max_val, mean_val)

    input_df = pd.DataFrame([input_data])
    input_scaled = pd.DataFrame(scaler.transform(input_df), columns=X.columns)

    prob = model.predict(input_scaled)[0]
    label = "🔴 Malignant" if prob >= 0.5 else "🟢 Benign"

    col1, col2, col3 = st.columns(3)
    col1.metric("Diagnosis", label)
    col2.metric("Malignancy Probability", f"{prob:.1%}")
    col3.metric("Confidence", f"{max(prob, 1-prob):.1%}")

    st.progress(float(prob))
    st.markdown("---")
    st.subheader("Batch Predictions on Test Set")

    from sklearn.model_selection import train_test_split
    _, X_rem, _, y_rem = train_test_split(X, data["target"], train_size=0.6, random_state=123, stratify=data["target"])
    _, X_test, _, y_test = train_test_split(X_rem, y_rem, test_size=0.5, random_state=123, stratify=y_rem)
    X_test_sc = pd.DataFrame(scaler.transform(X_test), columns=X.columns)

    preds = model.predict(X_test_sc)
    results = pd.DataFrame({
        "Malignancy Probability": preds.round(4),
        "Predicted": ["Malignant" if p >= 0.5 else "Benign" for p in preds],
        "Actual":    ["Malignant" if a == 1 else "Benign" for a in y_test.values]
    })
    results["Correct"] = results["Predicted"] == results["Actual"]
    st.dataframe(results.head(20))
    st.success(f"Accuracy: {results.Correct.mean():.1%} on test set")

except Exception as e:
    st.error(f"Make sure MLflow server is running. Error: {e}")
    st.info("Run: mlflow ui --port=5003  |  mlflow models serve -m models:/breast_cancer_classifier/production -p 5001")
