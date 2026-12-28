
import streamlit as st
import pandas as pd
import joblib

# Load trained model
saved = joblib.load("house_price_model.pkl")

model = saved["model"]
mae = saved["mae"]
columns = saved["columns"]
input_ranges = saved["input_ranges"]
categories = saved["categories"]

# Website title
st.title("California House Price Predictor")
st.write("Enter house details to predict the price.")

# Input validation
def check_input(user_input):
    errors = []

    for col, limits in input_ranges.items():

        if col not in user_input:
            errors.append(f"Missing input column: {col}")
            continue

        value = user_input[col]

        if value < limits["min"] or value > limits["max"]:
            errors.append(
                f"{col} is outside the allowed range."
            )

    if user_input["ocean_proximity"] not in categories:
        errors.append("Invalid ocean proximity.")

    return errors


# Input form
with st.form("house_form"):

    longitude = st.number_input(
        "Longitude", value=-122.23
    )

    latitude = st.number_input(
        "Latitude", value=37.88
    )

    housing_median_age = st.number_input(
        "Housing Median Age", min_value=0.0, value=20.0
    )

    total_rooms = st.number_input(
        "Total Rooms", min_value=0.0, value=1000.0
    )

    total_bedrooms = st.number_input(
        "Total Bedrooms", min_value=0.0, value=200.0
    )

    population = st.number_input(
        "Population", min_value=0.0, value=500.0
    )

    households = st.number_input(
        "Households", min_value=0.0, value=150.0
    )

    median_income = st.number_input(
        "Median Income", min_value=0.0, value=3.0
    )

    ocean_proximity = st.selectbox(
        "Ocean Proximity",
        categories
    )

    submit = st.form_submit_button(
        "Predict House Price"
    )


# Prediction
if submit:

    user_input = {
        "longitude": longitude,
        "latitude": latitude,
        "housing_median_age": housing_median_age,
        "total_rooms": total_rooms,
        "total_bedrooms": total_bedrooms,
        "population": population,
        "households": households,
        "median_income": median_income,
        "ocean_proximity": ocean_proximity
    }

    errors = check_input(user_input)

    if errors:
        for error in errors:
            st.error(error)

    else:
        input_df = pd.DataFrame([user_input])

        input_encoded = pd.get_dummies(
            input_df,
            columns=["ocean_proximity"]
        )

        input_encoded = input_encoded.reindex(
            columns=columns,
            fill_value=0
        )

        prediction = model.predict(input_encoded)[0]

        st.success(
            f"Predicted House Price: ${prediction:,.2f}"
        )

        st.info(
            f"Usual Prediction Error: ±${mae:,.2f}"
        )

        st.write(
            f"Estimated range: "
            f"${max(0, prediction-mae):,.2f} – "
            f"${prediction+mae:,.2f}"
        )
