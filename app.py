# Import required libraries

import streamlit as st

import pandas as pd

import numpy as np

import joblib

import json

from pathlib import Path


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(

    page_title="California Housing Price Prediction",

    page_icon="🏠",

    layout="wide"

)


# ==========================================
# 2. LOAD TRAINED MODEL
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "house_price_model.pkl"

METRICS_PATH = BASE_DIR / "model_metrics.json"


if not MODEL_PATH.exists():

    st.error(
        "Model file not found. Please run the Jupyter Notebook first."
    )

    st.stop()


model = joblib.load(MODEL_PATH)


# Load evaluation metrics

metrics = {}

if METRICS_PATH.exists():

    with open(METRICS_PATH, "r") as file:

        metrics = json.load(file)


# ==========================================
# 3. APPLICATION TITLE
# ==========================================

st.title("🏠 California Housing Price Prediction")

st.write(
    "Predict California house prices using Machine Learning."
)


st.markdown("---")


# ==========================================
# 4. PROJECT INFORMATION
# ==========================================

st.header("Project Information")


col1, col2, col3 = st.columns(3)


col1.metric("Dataset Records", "20,640")

col2.metric("Machine Learning Models", "3")

col3.metric("Selected Model", metrics.get("Model", "Not available"))


st.markdown("---")


# ==========================================
# 5. USER INPUT SECTION
# ==========================================

st.header("Enter House Details")


col1, col2 = st.columns(2)


with col1:

    longitude = st.number_input(

        "Longitude",

        value=-120.0

    )


    latitude = st.number_input(

        "Latitude",

        value=36.0

    )


    housing_median_age = st.number_input(

        "Housing Median Age",

        min_value=1,

        max_value=52,

        value=25

    )


    total_rooms = st.number_input(

        "Total Rooms",

        min_value=1,

        value=2000

    )


    total_bedrooms = st.number_input(

        "Total Bedrooms",

        min_value=0,

        value=400

    )


with col2:

    population = st.number_input(

        "Population",

        min_value=1,

        value=1000

    )


    households = st.number_input(

        "Households",

        min_value=1,

        value=350

    )


    median_income = st.number_input(

        "Median Income",

        min_value=0.0,

        value=3.5

    )


    ocean_proximity = st.selectbox(

        "Ocean Proximity",

        [

            "<1H OCEAN",

            "INLAND",

            "ISLAND",

            "NEAR BAY",

            "NEAR OCEAN"

        ]

    )


# ==========================================
# 6. PREDICTION BUTTON
# ==========================================

if st.button("Predict House Price"):


    # Create input DataFrame

    input_data = pd.DataFrame({

        "longitude": [longitude],

        "latitude": [latitude],

        "housing_median_age": [housing_median_age],

        "total_rooms": [total_rooms],

        "total_bedrooms": [total_bedrooms],

        "population": [population],

        "households": [households],

        "median_income": [median_income],

        "ocean_proximity": [ocean_proximity]

    })


    # ======================================
    # 7. FEATURE ENGINEERING
    # ======================================

    input_data["rooms_per_household"] = (

        input_data["total_rooms"] /

        input_data["households"].replace(0, np.nan)

    )


    input_data["bedrooms_per_room"] = (

        input_data["total_bedrooms"] /

        input_data["total_rooms"].replace(0, np.nan)

    )


    input_data["population_per_household"] = (

        input_data["population"] /

        input_data["households"].replace(0, np.nan)

    )


    # ======================================
    # 8. PREDICT HOUSE PRICE
    # ======================================

    prediction = model.predict(input_data)


    # ======================================
    # 9. DISPLAY RESULT
    # ======================================

    st.success(

        f"Estimated House Price: ${prediction[0]:,.2f}"

    )


    st.subheader("House Details")

    st.dataframe(input_data)


# ==========================================
# 10. MODEL PERFORMANCE
# ==========================================

st.markdown("---")

st.header("Model Performance")


if metrics:

    col1, col2, col3 = st.columns(3)


    col1.metric(

        "MAE",

        f"${metrics['MAE']:,.2f}"

    )


    col2.metric(

        "MSE",

        f"{metrics['MSE']:,.2f}"

    )


    col3.metric(

        "R² Score",

        f"{metrics['R2 Score']:.4f}"

    )


else:

    st.info("Run the training notebook to generate model metrics.")


# ==========================================
# 11. FOOTER
# ==========================================

st.markdown("---")

st.write(

    "California Housing Price Prediction | "

    "Machine Learning Project"

)