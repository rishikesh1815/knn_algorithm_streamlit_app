import streamlit as st
import numpy as np
import joblib
import matplotlib.pyplot as plt

# load model and scaler
model = joblib.load("knn_mymodel.pkl")
scaler = joblib.load("scaler.pkl")

st.title("KNN Purchase Prediction App")
st.write("Predict whether a customer will purchase based on Age and Salary")

# user inputs
age = st.number_input("Enter Age", min_value=18, max_value=100, value=30)
salary = st.number_input("Enter Salary", min_value=10000, max_value=150000, value=30000)

if st.button("Predict"):
    # prepare input
    new_data = np.array([[age, salary]])
    new_data_scaled = scaler.transform(new_data)

    # prediction
    prediction = model.predict(new_data_scaled)

    if prediction[0] == 1:
        st.success("✅ Customer will PURCHASE the product")
    else:
        st.error("❌ Customer will NOT purchase the product")

    # st.write("Scaled Input Values:", new_data_scaled)
