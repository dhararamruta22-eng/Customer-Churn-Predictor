import streamlit as st
import pickle
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load model and encoders
model = pickle.load(open("customer_churn_model.pkl", "rb"))
encoders = pickle.load(open("churn_encoders.pkl", "rb"))

st.title("Customer Churn Prediction")

# User inputs
gender = st.selectbox("Gender", ["Male", "Female"])
tenure = st.number_input("Tenure (months)", 0, 72)
monthly_charges = st.number_input("Monthly Charges", 0.0, 200.0)
contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])

# Create input dataframe
input_data = pd.DataFrame({
    "gender": [gender],
    "tenure": [tenure],
    "MonthlyCharges": [monthly_charges],
    "Contract": [contract]
})

# Encode input
for col in input_data.columns:
    if col in encoders:
        input_data[col] = encoders[col].transform(input_data[col])

# Prediction
if st.button("Predict"):
    result = model.predict(input_data)[0]

    if result == 1:
        st.error("Customer is likely to churn ❌")
    else:
        st.success("Customer will stay ✅")


# Churn count
sns.countplot(x="Churn", data=df)
plt.title("Churn Distribution")
plt.show()

# Tenure vs churn
sns.boxplot(x="Churn", y="tenure", data=df)
plt.title("Tenure vs Churn")
plt.show()

# Monthly charges vs churn
sns.boxplot(x="Churn", y="MonthlyCharges", data=df)
plt.title("Monthly Charges vs Churn")
plt.show()