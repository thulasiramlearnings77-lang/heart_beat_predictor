import streamlit as st
import requests
import timeit
import pandas as pd

# API_URL = "http://localhost:8000/predict"
API_URL = "https://heart_disease_predictor-turbulent-jackal-kk.cfapps.us10-001.hana.ondemand.com/predict"
TIMOUT = 30 # seconds

st.title("Heart Disease Predictor")
st.write("Enter patient details to predict the likelihood of heart disease.")

#input fields for patient data
name = st.text_input("Patient Name")
age = st.number_input("Age", min_value=0, max_value=120, value=30)
weight = st.number_input("Weight (kg)", min_value=0.0, max_value=300.0, value=70.0)
blood_sugar = st.number_input("Blood Sugar (mg/dL)", min_value=0.0, max_value=500.0, value=100.0)
blood_pressure = st.number_input("Blood Pressure (mmHg)", min_value=0.0, max_value=300.0, value=120.0)
smoker = st.selectbox("Smoker", options=[0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
chronic_disease = st.selectbox("Chronic Disease", options=[0, 1])
diabetic = st.selectbox("Diabetic", options=[0, 1])
alcoholic = st.selectbox("Alcoholic", options=[0, 1])

if st.button("Predict"):
    patient_data = {
        "name": name,
        "age": age,
        "weight": weight,
        "blooddSugar": blood_sugar,
        "bloodPressure": blood_pressure,
        "smoker": smoker,
        "chronic_disease": chronic_disease,
        "diabetic": diabetic,
        "alcoholic": alcoholic
    }

    with st.spinner("Making Prediction..."):
        try:
            response = requests.post(API_URL, json=patient_data, timeout=TIMOUT, verify=False)
            response.raise_for_status()  # Raise an error for bad status codes
            result = response.json()
            st.success("Prediction completed!")

            risk_icons = {
                "Low": "🟢",
                "Medium": "🟡",
                "High": "🔴"
            }

            col1, col2 = st.columns(2)
            with col1:
                st.metric("Patient Name", result["patient_name"])
                st.metric("Age", result["patient_age"])

            with col2:
                st.metric("Risk Level", f"{risk_icons.get(result['risk_level'], '❓')} {result['risk_level']}")
                st.metric("Probability", f"{result['probability']:.2%}")

            st.info(f"📋 {result['final_observation']}")

            results_df = {
                "Metric": ["Patient Name", "Patient Age", "Prediction", "Probability", "Risk Level", "Observation"],
                "Value": [
                    result["patient_name"],
                    result["patient_age"],
                    "Positive" if result["prediction"] == 1 else "Negative",
                    f"{result['probability']:.2%}",
                    f"{risk_icons.get(result['risk_level'], '❓')} {result['risk_level']}",
                    result["final_observation"]
                ]
            }

            st.table(results_df)

        except requests.exceptions.Timeout:
            st.error("The request timed out. Please try again later.")
        except requests.exceptions.RequestException as e:
            st.error(f"Request failed: {e}")
                            

if __name__ == "__main__":
    st.write("Ready to make Predictions") 
