import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder

# ----------- TRAIN MODEL ON STATIC DATA -----------
# Sample data for demo
data = pd.DataFrame({
    'income': [5000, 3000, 8000, 4000, 10000],
    'credit_score': [700, 600, 800, 650, 720],
    'employment_status': ['yes', 'no', 'yes', 'yes', 'no'],
    'loan_approved': [1, 0, 1, 0, 1]
})

le = LabelEncoder()
data['employment_status'] = le.fit_transform(data['employment_status'])

X = data.drop('loan_approved', axis=1)
y = data['loan_approved']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model = RandomForestClassifier(class_weight='balanced', random_state=42)
model.fit(X_scaled, y)

# ----------- STREAMLIT WEB APP -----------

st.set_page_config(page_title="Loan Approval Predictor", page_icon="🏦")
st.title("🏦 Loan Approval Prediction App")

st.write("Fill in the applicant details below:")

# Form inputs
income = st.number_input("Applicant Income ($)", min_value=1000, max_value=100000, value=5000)
credit_score = st.slider("Credit Score", min_value=300, max_value=850, value=700)
employment_status = st.selectbox("Employment Status", ['yes', 'no'])

# Prepare input
user_data = pd.DataFrame({
    'income': [income],
    'credit_score': [credit_score],
    'employment_status': [1 if employment_status == 'yes' else 0]
})

user_scaled = scaler.transform(user_data)

# Predict button
if st.button("Check Loan Approval"):
    prediction = model.predict(user_scaled)[0]
    probability = model.predict_proba(user_scaled)[0][1]

    if prediction == 1:
        st.success(f"✅ Loan Approved (Confidence: {probability*100:.2f}%)")
    else:
        st.error(f"❌ Loan Not Approved (Confidence: {(1 - probability)*100:.2f}%)")
