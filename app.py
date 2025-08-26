import streamlit as st
import joblib
import pandas as pd

# Load model and scaler once
model = joblib.load('credit_fraud.pkl')
scaler = joblib.load('amount_scaler.pkl')

st.title("Credit Card Fraud Detection")

st.write("Enter transaction details to predict fraud:")

# Input fields for all features V1 to V28 and Amount
V1 = st.number_input('V1')
V2 = st.number_input('V2')
V3 = st.number_input('V3')
V4 = st.number_input('V4')
V5 = st.number_input('V5')
V6 = st.number_input('V6')
V7 = st.number_input('V7')
V8 = st.number_input('V8')
V9 = st.number_input('V9')
V10 = st.number_input('V10')
V11 = st.number_input('V11')
V12 = st.number_input('V12')
V13 = st.number_input('V13')
V14 = st.number_input('V14')
V15 = st.number_input('V15')
V16 = st.number_input('V16')
V17 = st.number_input('V17')
V18 = st.number_input('V18')
V19 = st.number_input('V19')
V20 = st.number_input('V20')
V21 = st.number_input('V21')
V22 = st.number_input('V22')
V23 = st.number_input('V23')
V24 = st.number_input('V24')
V25 = st.number_input('V25')
V26 = st.number_input('V26')
V27 = st.number_input('V27')
V28 = st.number_input('V28')
Amount = st.number_input('Amount')

if st.button('Predict'):
    input_data = {
        'V1': V1,
        'V2': V2,
        'V3': V3,
        'V4': V4,
        'V5': V5,
        'V6': V6,
        'V7': V7,
        'V8': V8,
        'V9': V9,
        'V10': V10,
        'V11': V11,
        'V12': V12,
        'V13': V13,
        'V14': V14,
        'V15': V15,
        'V16': V16,
        'V17': V17,
        'V18': V18,
        'V19': V19,
        'V20': V20,
        'V21': V21,
        'V22': V22,
        'V23': V23,
        'V24': V24,
        'V25': V25,
        'V26': V26,
        'V27': V27,
        'V28': V28,
        'Amount': Amount
    }

    # Convert input dict to DataFrame with one record
    input_df = pd.DataFrame([input_data])

    # Scale 'Amount' feature
    input_df['Amount_scaled'] = scaler.transform(input_df[['Amount']])
    input_df = input_df.drop('Amount', axis=1)

    # Predict fraud probability and class with threshold = 0.5
    fraud_prob = model.predict_proba(input_df)[:, 1][0]
    threshold = 0.5
    prediction = 1 if fraud_prob > threshold else 0

    st.write(f"Prediction: {'Fraud' if prediction == 1 else 'Legitimate Transaction'}")
    st.write(f"Fraud Probability: {fraud_prob:.4f}")
