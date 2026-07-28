import streamlit as st
import numpy as np
import pickle

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense


# -------------------------------
# Page Configuration
# -------------------------------

st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="centered"
)


# -------------------------------
# Load Scaler
# -------------------------------

scaler = pickle.load(open("scaler.pkl", "rb"))


# -------------------------------
# ANN Model Architecture
# -------------------------------

model = Sequential([
    Dense(32, activation="relu", input_shape=(11,)),
    Dense(16, activation="relu"),
    Dense(1, activation="sigmoid")
])


model.load_weights("heart_weights.weights.h5")


# -------------------------------
# Title
# -------------------------------

st.title("❤️ Heart Disease Prediction using ANN")

st.write(
"""
This application predicts whether a person has a risk of heart disease
using an Artificial Neural Network trained on clinical parameters.
"""
)


# -------------------------------
# Model Accuracy
# -------------------------------

st.sidebar.header("📊 Model Performance")

accuracy = 0.85

st.sidebar.metric(
    label="ANN Model Accuracy",
    value=f"{accuracy*100:.2f}%"
)


# -------------------------------
# User Inputs
# -------------------------------

st.header("Enter Patient Details")


age = st.number_input(
    "Age",
    1,
    100,
    50
)


sex = st.selectbox(
    "Sex",
    [0,1],
    format_func=lambda x:
    "Female (0)" if x==0 else "Male (1)"
)


cp = st.selectbox(
    "Chest Pain Type",
    [0,1,2,3],
    format_func=lambda x:
    {
        0:"Typical Angina (0)",
        1:"Atypical Angina (1)",
        2:"Non-Anginal Pain (2)",
        3:"Asymptomatic (3)"
    }[x]
)


trestbps = st.number_input(
    "Resting Blood Pressure",
    80,
    200,
    120
)


chol = st.number_input(
    "Cholesterol Level",
    100,
    600,
    200
)


fbs = st.selectbox(
    "Fasting Blood Sugar",
    [0,1],
    format_func=lambda x:
    "≤120 mg/dl (0)" if x==0
    else ">120 mg/dl (1)"
)


restecg = st.selectbox(
    "Resting ECG",
    [0,1,2],
    format_func=lambda x:
    {
        0:"Normal (0)",
        1:"ST-T Abnormality (1)",
        2:"Left Ventricular Hypertrophy (2)"
    }[x]
)


thalach = st.number_input(
    "Maximum Heart Rate",
    60,
    220,
    150
)


exang = st.selectbox(
    "Exercise Induced Angina",
    [0,1],
    format_func=lambda x:
    "No (0)" if x==0
    else "Yes (1)"
)


oldpeak = st.number_input(
    "Oldpeak",
    0.0,
    6.0,
    1.0
)


slope = st.selectbox(
    "ST Slope",
    [0,1,2],
    format_func=lambda x:
    {
        0:"Upsloping (0)",
        1:"Flat (1)",
        2:"Downsloping (2)"
    }[x]
)


# -------------------------------
# Prediction
# -------------------------------

if st.button("🔍 Predict Heart Disease"):


    input_data = np.array([[
        age,
        sex,
        cp,
        trestbps,
        chol,
        fbs,
        restecg,
        thalach,
        exang,
        oldpeak,
        slope
    ]])


    input_scaled = scaler.transform(input_data)


    prediction = model.predict(input_scaled)


    probability = prediction[0][0]


    st.subheader("Prediction Result")


    if probability >= 0.5:

        st.error(
            "⚠️ High Risk: Heart Disease Detected"
        )

        st.write(
            f"Risk Probability: {probability*100:.2f}%"
        )

    else:

        st.success(
            "✅ Low Risk: No Heart Disease Detected"
        )

        st.write(
            f"Risk Probability: {(1-probability)*100:.2f}%"
        )


# -------------------------------
# Dataset Information
# -------------------------------

st.divider()

st.subheader("📌 Feature Information")

st.write(
"""
**Binary Features:**

- Sex:
  - 0 → Female
  - 1 → Male

- Fasting Blood Sugar:
  - 0 → ≤120 mg/dl
  - 1 → >120 mg/dl

- Exercise Angina:
  - 0 → No
  - 1 → Yes


**Categorical Features:**

Chest Pain Type:
- 0 → Typical Angina
- 1 → Atypical Angina
- 2 → Non-Anginal Pain
- 3 → Asymptomatic


Rest ECG:
- 0 → Normal
- 1 → ST-T Abnormality
- 2 → Left Ventricular Hypertrophy


ST Slope:
- 0 → Upsloping
- 1 → Flat
- 2 → Downsloping
"""
)
