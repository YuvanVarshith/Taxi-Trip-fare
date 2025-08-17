import streamlit as st
import pickle
import pandas as pd

# Load the trained model (make sure this is the correct pickle)
with open('/home/Data Science/TripFare_Predicting_Urban_Taxi Fare_with_Machine_Learning/app/random_forest_model.pkl', 'rb') as file:
    model = pickle.load(file)

st.title("🚖 Taxi Fare Predictor")

# Inputs for all features used in training
trip_distance = st.number_input("Trip Distance", value=1.0)
trip_duration = st.number_input("Trip Duration (minutes)", value=10.0)
pickup_longitude = st.number_input("Pickup Longitude", value=0.0)
pickup_latitude = st.number_input("Pickup Latitude", value=0.0)
tolls_amount = st.number_input("Tolls Amount", value=0.0)
dropoff_longitude = st.number_input("Dropoff Longitude", value=0.0)
dropoff_latitude = st.number_input("Dropoff Latitude", value=0.0)
tip_amount = st.number_input("Tip Amount", value=0.0)
pickup_hour = st.number_input("Pickup Hour", min_value=0, max_value=23, value=12)
RatecodeID = st.number_input("RatecodeID", min_value=1, max_value=6, value=1)
VendorID = st.number_input("VendorID", min_value=1, max_value=2, value=1)
passenger_count = st.number_input("Passenger Count", min_value=1, max_value=8, value=1)


input_df = pd.DataFrame([[
    trip_distance,
    trip_duration,
    pickup_longitude,
    pickup_latitude,
    tolls_amount,
    dropoff_longitude,
    dropoff_latitude,
    tip_amount,
    pickup_hour,
    RatecodeID,
    VendorID,
    passenger_count
]], columns=model.feature_names_in_)

if st.button("Predict Fare"):
    fare_prediction = model.predict(input_df)[0]
    st.success(f"💰 Predicted Fare Amount: ${fare_prediction:.2f}")