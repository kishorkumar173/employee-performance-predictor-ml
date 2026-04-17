import streamlit as st
import pandas as pd
import joblib

# Load model
model = joblib.load("models/model.pkl")
columns = joblib.load("models/columns.pkl")
st.title("Employee Performance Predictor")

st.write("Enter employee details")

# Inputs
age = st.slider("Age", 18, 60, 30)
income = st.number_input("Monthly Income", 1000, 200000, 50000)
daily_rate = st.number_input("Daily Rate", 100, 2000, 800)
distance = st.slider("Distance From Home", 1, 30, 10)
experience = st.slider("Total Working Years", 0, 40, 5)

# Create input dataframe
# Create empty dataframe with all columns
input_data = pd.DataFrame(columns=columns)

# Add values (only important ones)
input_data.loc[0] = 0

input_data['Age'] = age
input_data['MonthlyIncome'] = income
input_data['DailyRate'] = daily_rate
input_data['DistanceFromHome'] = distance
input_data['TotalWorkingYears'] = experience

# Predict
if st.button("Predict"):
    prediction = model.predict(input_data)

    if prediction[0] == 3:
        st.success("Performance: Medium")
    elif prediction[0] == 4:
        st.success("Performance: High")
    else:
        st.warning("Performance: Low")