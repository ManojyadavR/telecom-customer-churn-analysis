import os
import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = "models/churn_pipeline.pkl"

st.set_page_config(page_title="Telecom Churn Predictor", page_icon="📱", layout="centered")

st.title("📱 Telecom Customer Churn Prediction")
st.write("Enter customer details below and click **Predict Churn**.")

if not os.path.exists(MODEL_PATH):
    st.error(
        "Model file not found. Please run the training notebook first. "
        "It will create: models/churn_pipeline.pkl"
    )
    st.stop()

try:
    model = joblib.load(MODEL_PATH)
except Exception as e:
    st.error("Could not load the model. Retrain the model using the fixed notebook.")
    st.exception(e)
    st.stop()

with st.form("prediction_form"):
    st.subheader("Customer Details")

    telecom_partner = st.selectbox(
        "Telecom Partner",
        ["Airtel", "Jio", "Vodafone", "BSNL", "Other"]
    )

    gender = st.selectbox("Gender", ["Male", "Female", "Other"])

    age = st.slider("Age", 18, 100, 30)

    state = st.text_input("State", value="Karnataka")
    city = st.text_input("City", value="Bangalore")
    pincode = st.number_input("Pincode", min_value=100000, max_value=999999, value=560001, step=1)

    num_dependents = st.number_input("Number of Dependents", min_value=0, max_value=20, value=0, step=1)

    estimated_salary = st.number_input("Estimated Salary", min_value=0.0, value=30000.0, step=500.0)

    calls_made = st.number_input("Calls Made", min_value=0.0, value=50.0, step=1.0)
    sms_sent = st.number_input("SMS Sent", min_value=0.0, value=20.0, step=1.0)
    data_used = st.number_input("Data Used", min_value=0.0, value=5.0, step=0.5)

    registration_year = st.number_input("Registration Year", min_value=2000, max_value=2030, value=2024, step=1)
    registration_month = st.slider("Registration Month", 1, 12, 1)

    submitted = st.form_submit_button("Predict Churn")

if submitted:
    input_df = pd.DataFrame([{
        "telecom_partner": telecom_partner,
        "gender": gender,
        "age": age,
        "state": state,
        "city": city,
        "pincode": pincode,
        "num_dependents": num_dependents,
        "estimated_salary": estimated_salary,
        "calls_made": calls_made,
        "sms_sent": sms_sent,
        "data_used": data_used,
        "registration_year": registration_year,
        "registration_month": registration_month
    }])

    try:
        prediction = model.predict(input_df)[0]

        if hasattr(model, "predict_proba"):
            probability = model.predict_proba(input_df)[0][1]
            st.write(f"Churn probability: **{probability:.2%}**")

        if prediction == 1:
            st.error("Customer is likely to Churn ❌")
        else:
            st.success("Customer is likely to Stay ✅")

    except Exception as e:
        st.error("Prediction failed. Please retrain the model using the fixed notebook.")
        st.exception(e)
