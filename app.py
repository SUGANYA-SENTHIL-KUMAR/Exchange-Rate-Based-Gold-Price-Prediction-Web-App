import streamlit as st
import numpy as np
import pickle

st.title("Gold Price Predictor 🪙")
st.write("Enter USD → INR exchange rate to get the current gold price per gram.")

# Load model + scaler
scaler = pickle.load(open("scaler.pkl", "rb"))
model = pickle.load(open("regressor.pkl", "rb"))

# Input
usd_inr = st.number_input("USD to INR Exchange Rate", value=83.0)

# Predict button
if st.button("Predict Gold Price"):
    scaled_input = scaler.transform(np.array(usd_inr).reshape(1, -1))
    prediction = round(model.predict(scaled_input)[0][0], 2)

    st.success(f"💰 Current gold price per gram: **₹{prediction}**")
