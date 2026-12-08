
import streamlit as st
import pandas as pd
import numpy as np

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏡",
    layout="wide"
)

st.title("🏡 House Price Prediction")
st.write("Predict median house values using Machine Learning.")

@st.cache_resource
def train_models():
    data = fetch_california_housing(as_frame=True)
    X = data.data
    y = data.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(),
        "Random Forest": RandomForestRegressor(
            n_estimators=100, random_state=42
        )
    }

    results = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        results[name] = {
            "model": model,
            "MAE": mean_absolute_error(y_test, predictions),
            "RMSE": np.sqrt(mean_squared_error(y_test, predictions)),
            "R2 Score": r2_score(y_test, predictions)
        }

    return results

with st.spinner("Training machine learning models..."):
    results = train_models()

st.success("Models are ready!")

st.sidebar.header("Prediction Settings")

selected_model = st.sidebar.selectbox(
    "Choose Machine Learning Model",
    list(results.keys())
)

st.sidebar.subheader("Enter House Details")

med_inc = st.sidebar.slider("Median Income", 0.5, 15.0, 3.5)
house_age = st.sidebar.slider("House Age", 1.0, 52.0, 20.0)
ave_rooms = st.sidebar.slider("Average Rooms", 1.0, 15.0, 5.0)
ave_bedrooms = st.sidebar.slider("Average Bedrooms", 0.5, 5.0, 1.0)
population = st.sidebar.slider("Population", 1.0, 5000.0, 1000.0)
ave_occup = st.sidebar.slider("Average Occupancy", 1.0, 10.0, 3.0)
latitude = st.sidebar.slider("Latitude", 32.0, 42.0, 34.0)
longitude = st.sidebar.slider("Longitude", -125.0, -114.0, -118.0)

input_data = pd.DataFrame([{
    "MedInc": med_inc,
    "HouseAge": house_age,
    "AveRooms": ave_rooms,
    "AveBedrms": ave_bedrooms,
    "Population": population,
    "AveOccup": ave_occup,
    "Latitude": latitude,
    "Longitude": longitude
}])

st.subheader("Prediction")

if st.button("Predict House Price", type="primary"):
    model = results[selected_model]["model"]
    prediction = model.predict(input_data)[0]

    st.metric(
        "Estimated Median House Value",
        f"${prediction * 100000:,.2f}"
    )

    st.info(
        "This estimate is based on the California Housing dataset. "
        "It represents a median area-level house value, not an exact "
        "price for an individual property."
    )

st.divider()

st.subheader("Model Performance Comparison")

metrics = pd.DataFrame({
    name: {
        "MAE": values["MAE"],
        "RMSE": values["RMSE"],
        "R² Score": values["R2 Score"]
    }
    for name, values in results.items()
}).T

st.dataframe(metrics.style.format("{:.4f}"), use_container_width=True)

st.subheader("Model Comparison")

st.bar_chart(metrics[["R2 Score"]])

st.caption("Built using Python, Streamlit, Pandas and Scikit-learn.")
