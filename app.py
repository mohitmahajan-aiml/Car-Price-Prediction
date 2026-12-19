
import streamlit as st
import pandas as pd
import joblib
import os

st.set_page_config(
    page_title="Car Price AI",
    page_icon="🚗",
    layout="wide"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model = joblib.load(os.path.join(BASE_DIR, "car_price_model.pkl"))
model_columns = joblib.load(os.path.join(BASE_DIR, "model_columns.pkl"))
categories = joblib.load(os.path.join(BASE_DIR, "category_options.pkl"))

st.markdown("""
<style>
.stApp {
    background-color: #101827;
    color: white;
}
h1, h2, h3, p, label {
    color: white !important;
}
div.stButton > button {
    background-color: #2563eb;
    color: white;
    border-radius: 10px;
    height: 50px;
    width: 100%;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

st.title("🚗 Car Price Prediction AI")
st.subheader("Smart Used Car Valuation System")
st.write("Predict the estimated resale price of a car using Machine Learning.")

st.divider()

st.header("Enter Your Car Details")

with st.form("car_form"):

    col1, col2 = st.columns(2)

    with col1:
        brand = st.selectbox("Car Brand", categories["Brand"])
        car_model = st.selectbox("Car Model", categories["Model"])
        year = st.number_input("Manufacturing Year", 1990, 2026, 2020)
        km = st.number_input("Kilometers Driven", min_value=0, value=30000)
        fuel = st.selectbox("Fuel Type", categories["Fuel_Type"])

    with col2:
        transmission = st.selectbox("Transmission", categories["Transmission"])
        owner = st.selectbox("Owner Type", categories["Owner_Type"])
        mileage = st.number_input("Mileage", min_value=0.0, value=18.0)
        engine = st.number_input("Engine CC", min_value=0, value=1200)

    submit = st.form_submit_button("🚀 Predict Car Price")

if submit:

    input_data = pd.DataFrame([{
        "Brand": brand,
        "Model": car_model,
        "Year": year,
        "Kilometers_Driven": km,
        "Fuel_Type": fuel,
        "Transmission": transmission,
        "Owner_Type": owner,
        "Mileage": mileage,
        "Engine_CC": engine
    }])

    input_encoded = pd.get_dummies(
        input_data,
        columns=[
            "Brand", "Model", "Fuel_Type",
            "Transmission", "Owner_Type"
        ],
        dtype=int
    )

    input_encoded = input_encoded.reindex(
        columns=model_columns,
        fill_value=0
    )

    prediction = model.predict(input_encoded)[0]

    st.divider()
    st.success(f"Estimated Car Price: ₹ {prediction:.2f} Lakh")

st.divider()
st.caption("Built with Python | Machine Learning | Scikit-learn | Streamlit")
