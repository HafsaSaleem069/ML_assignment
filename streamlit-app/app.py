"""Teaching demos for Titanic survival and heart disease prediction."""

import pickle
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.preprocessing import LabelEncoder

st.set_page_config(page_title="Prediction Systems", page_icon="📊", layout="centered")

APP_DIR = Path(__file__).parent


@st.cache_resource
def load_pickle(path):
    with path.open("rb") as model_file:
        return pickle.load(model_file)


@st.cache_resource
def build_label_encoders():
    return {
        "PClass": LabelEncoder().fit(["First", "Second", "Third"]),
        "Gender": LabelEncoder().fit(["Male", "Female"]),
        "Sibling": LabelEncoder().fit(["Zero", "One", "Two", "Three"]),
        "Embarked": LabelEncoder().fit(["Southampton", "Cherbourg", "Queenstown"]),
    }


st.title("📊 Prediction Systems")
st.write("Explore the Titanic survival and heart disease prediction demos.")
titanic_tab, heart_tab = st.tabs(["🚢 Titanic Survival", "❤️ Heart Disease"])

with titanic_tab:
    model = load_pickle(APP_DIR / "svc_trained_model.pkl")
    encoders = build_label_encoders()
    st.header("Titanic Passenger Survival Predictor")
    st.markdown(
        "Choose a passenger's details. The trained Support Vector Classifier (SVC) "
        "predicts whether they would have survived.\n\n"
        "*Held-out accuracy: **80%** on a 100-row toy dataset.*"
    )
    st.divider()
    col1, col2 = st.columns(2)
    with col1:
        pclass = st.selectbox("Passenger Class (PClass)", ["First", "Second", "Third"], index=2)
        gender = st.selectbox("Gender", ["Male", "Female"])
    with col2:
        sibling = st.selectbox("Siblings/Spouses Aboard", ["Zero", "One", "Two", "Three"])
        embarked = st.selectbox("Port of Embarkation", ["Southampton", "Cherbourg", "Queenstown"])

    if st.button("Predict Survival", type="primary", use_container_width=True):
        raw_input = pd.DataFrame({
            "PClass": [pclass], "Gender": [gender], "Sibling": [sibling], "Embarked": [embarked]
        })
        encoded = pd.DataFrame({column: encoders[column].transform(raw_input[column]) for column in raw_input})
        prediction = model.predict(encoded)[0]
        st.divider()
        st.success("### ✅ SURVIVED") if prediction == 1 else st.error("### ❌ NOT SURVIVED")
        with st.expander("See the encoded feature vector sent to the model"):
            st.dataframe(encoded, hide_index=True)
    st.caption("Predictions reflect patterns in a small teaching dataset, not a rigorous historical analysis.")

with heart_tab:
    heart_model = load_pickle(APP_DIR / "heart_svc_model.pkl")
    st.header("Heart Disease Prediction")
    st.markdown(
        "Enter the four attributes used to train this Support Vector Classifier: "
        "**age, sex, chest-pain type, and maximum heart rate**. The model uses the Cleveland "
        "subset of the UCI Heart Disease dataset and groups target values 1–4 as disease present."
    )
    st.divider()
    col1, col2 = st.columns(2)
    with col1:
        age = st.slider("Age (years)", min_value=20, max_value=90, value=50)
        sex = st.selectbox("Sex", ["Female", "Male"])
    with col2:
        chest_pain = st.selectbox(
            "Chest pain type",
            ["Typical angina", "Atypical angina", "Non-anginal pain", "Asymptomatic"],
        )
        max_heart_rate = st.slider("Maximum heart rate achieved (bpm)", 60, 220, 150)

    if st.button("Predict Heart Disease", type="primary", use_container_width=True):
        model_input = pd.DataFrame([{
            "age": float(age),
            "sex": 1.0 if sex == "Male" else 0.0,
            "cp": float(["Typical angina", "Atypical angina", "Non-anginal pain", "Asymptomatic"].index(chest_pain) + 1),
            "thalach": float(max_heart_rate),
        }])
        prediction = int(heart_model.predict(model_input)[0])
        st.divider()
        if prediction:
            st.warning("### ⚠️ Model predicts heart disease may be present")
        else:
            st.success("### ✅ Model predicts no heart disease")
        with st.expander("See the four input attributes sent to the model"):
            st.dataframe(model_input, hide_index=True)
    st.caption(
        "Educational demonstration only. This model is not a medical device and cannot diagnose "
        "or rule out heart disease. Seek advice from a qualified healthcare professional."
    )
