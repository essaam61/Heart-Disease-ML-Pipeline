"""Streamlit app for Heart Disease Prediction

Run:
    streamlit run ui/app.py
"""
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

st.set_page_config(page_title='Heart Disease Risk Predictor', layout='centered')
st.title('Heart Disease Risk Predictor')
st.write('Input patient measurements to get a prediction (binary: 0 = no disease, 1 = disease).')

# Path to model
MODEL_PATH = os.path.join('models', 'final_model.pkl')

if not os.path.exists(MODEL_PATH):
    st.warning('Trained model not found at models/final_model.pkl. Please run training script first.')
else:
    model = joblib.load(MODEL_PATH)
    # For simplicity, try to extract expected numeric input fields from the model if pipeline kroen
    st.sidebar.header('Patient inputs')
    # Ask user for a few common UCI heart-disease fields (if your dataset differs adjust names)
    age = st.sidebar.number_input('Age', min_value=1, max_value=120, value=60)
    trestbps = st.sidebar.number_input('Resting blood pressure (trestbps)', value=130)
    chol = st.sidebar.number_input('Serum cholesterol (chol)', value=246)
    thalach = st.sidebar.number_input('Max heart rate achieved (thalach)', value=150)
    oldpeak = st.sidebar.number_input('ST depression (oldpeak)', value=1.0, format='%.2f')
    # Categorical choices
    sex = st.sidebar.selectbox('Sex', options=[0,1], index=1)
    cp = st.sidebar.selectbox('Chest pain type (cp)', options=[0,1,2,3], index=1)
    fbs = st.sidebar.selectbox('Fasting blood sugar > 120 mg/dl (fbs)', options=[0,1], index=0)
    restecg = st.sidebar.selectbox('Resting electrocardiographic results (restecg)', options=[0,1,2], index=0)
    exang = st.sidebar.selectbox('Exercise induced angina (exang)', options=[0,1], index=0)
    slope = st.sidebar.selectbox('Slope of ST segment', options=[0,1,2], index=1)
    ca = st.sidebar.selectbox('Number of major vessels (0-3) colored by flourosopy', options=[0,1,2,3], index=0)
    thal = st.sidebar.selectbox('Thalassemia (thal)', options=[0,1,2,3], index=1)

    input_dict = {
        'age': age, 'sex': sex, 'cp': cp, 'trestbps': trestbps, 'chol': chol,
        'fbs': fbs, 'restecg': restecg, 'thalach': thalach, 'exang': exang,
        'oldpeak': oldpeak, 'slope': slope, 'ca': ca, 'thal': thal
    }
    input_df = pd.DataFrame([input_dict])
    st.subheader('Input data')
    st.write(input_df)

    if st.button('Predict'):
        pred = model.predict(input_df)
        proba = model.predict_proba(input_df)[:,1] if hasattr(model, 'predict_proba') else None
        st.write('Prediction (0 = no disease, 1 = disease):', int(pred[0]))
        if proba is not None:
            st.write(f'Predicted probability of disease: {proba[0]:.3f}')
