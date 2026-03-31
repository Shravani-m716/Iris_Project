# app.py
import streamlit as st
import numpy as np
import joblib
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

st.set_page_config(page_title="Iris Classifier", layout="centered")

st.title("Iris Classifier ")
st.markdown("Load a saved model + scaler and make predictions from sliders. ")

# --- Load model & scaler (show friendly errors) ---
try:
    model = joblib.load("iris_model.pkl")
    scaler = joblib.load("scaler.pkl")
except Exception as e:
    st.error("Couldn't load `iris_model.pkl` or `scaler.pkl` from this folder.")
    st.exception(e)
    st.stop()

st.write("Model:", type(model).__name__)
st.write("Classes:", list(model.classes_))

# --- Example presets (quick load) ---
examples = {
    "Custom": None,
    "Setosa (typical)": [5.1, 3.5, 1.4, 0.2],
    "Versicolor (typical)": [6.0, 2.9, 4.5, 1.5],
    "Virginica (typical)": [6.9, 3.1, 5.4, 2.1]
}

preset = st.selectbox("Load example (or pick Custom)", list(examples.keys()))

if preset != "Custom":
    default_vals = examples[preset]
else:
    # sensible defaults (medians)
    default_vals = [5.8, 3.0, 4.35, 1.3]

# --- Input sliders / inputs ---
col1, col2 = st.columns(2)
with col1:
    sepal_length = st.slider("Sepal length (cm)", 4.0, 8.0, float(default_vals[0]), 0.1)
    sepal_width  = st.slider("Sepal width  (cm)", 2.0, 4.5, float(default_vals[1]), 0.1)
with col2:
    petal_length = st.slider("Petal length (cm)", 1.0, 7.0, float(default_vals[2]), 0.1)
    petal_width  = st.slider("Petal width  (cm)", 0.1, 2.5, float(default_vals[3]), 0.1)

# --- Predict function ---
def predict_species(model, scaler, features):
    arr = np.array(features).reshape(1, -1)
    arr_scaled = scaler.transform(arr)
    pred = model.predict(arr_scaled)[0]
    probs = None
    if hasattr(model, "predict_proba"):
        prob_vals = model.predict_proba(arr_scaled)[0]
        probs = dict(zip(model.classes_, np.round(prob_vals, 3)))
    return pred, probs, arr_scaled

# --- Predict button ---
if st.button("Predict"):
    features = [sepal_length, sepal_width, petal_length, petal_width]
    try:
        pred, probs, arr_scaled = predict_species(model, scaler, features)
        st.success(f"Predicted species: **{pred}**")
        if probs is not None:
            st.subheader("Prediction probabilities")
            st.table(pd.DataFrame(list(probs.items()), columns=["Species","Probability"]))
        else:
            st.info("Model does not provide probabilities (no `predict_proba`).")
    except Exception as e:
        st.error("Prediction failed. Check that model and scaler are compatible.")
        st.exception(e)


