import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error

# Page configuration
st.set_page_config(
    page_title="Laptop Price Prediction",
    page_icon="💻",
    layout="centered"
)

# Title
st.title("💻 Laptop Price Prediction")
st.write("Predict laptop prices using Multiple Linear Regression.")

# Load dataset
@st.cache_data
def load_data():
    return pd.read_csv("laptop_data.csv")

data = load_data()

# Features and target
features = [
    "RAM_GB",
    "Storage_GB",
    "Processor_Score",
    "Screen_Size_Inches",
    "Weight_KG"
]

X = data[features]
y = data["Price_INR"]

# Train model
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

# Evaluation
predictions = model.predict(X_test)

r2 = r2_score(y_test, predictions)
mae = mean_absolute_error(y_test, predictions)

st.subheader("Enter Laptop Specifications")

# User inputs
ram = st.number_input("RAM (GB)", min_value=1, value=16)
storage = st.number_input("Storage (GB)", min_value=1, value=512)
processor = st.number_input(
    "Processor Score", min_value=1, value=4
)
screen = st.number_input(
    "Screen Size (Inches)", min_value=1.0,
    value=15.6, step=0.1
)
weight = st.number_input(
    "Weight (KG)", min_value=0.1,
    value=1.8, step=0.1
)

# Prediction
if st.button("Predict Laptop Price"):

    new_laptop = pd.DataFrame([{
        "RAM_GB": ram,
        "Storage_GB": storage,
        "Processor_Score": processor,
        "Screen_Size_Inches": screen,
        "Weight_KG": weight
    }])

    predicted_price = model.predict(new_laptop)[0]

    st.success(
        f"Estimated Laptop Price: ₹{predicted_price:,.2f}"
    )

st.divider()

st.subheader("Model Performance")

col1, col2 = st.columns(2)

col1.metric("R2 Score", f"{r2:.3f}")
col2.metric("Mean Absolute Error", f"₹{mae:,.2f}")

st.caption(
    "Educational project using a synthetic laptop dataset. "
    "Predictions are estimates, not live market prices."
)
