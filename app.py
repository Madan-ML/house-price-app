import streamlit as st
import pickle
import numpy as np
from pathlib import Path

MODEL_PATH = Path(__file__).parent / "simple_model.pkl"

@st.cache_data
def load_model(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def main():
    st.set_page_config(page_title="House Price Prediction", page_icon="🏠")
    st.title("🏠 House Price Prediction App")
    st.write("This app predicts the **house price** based on a few key features.")

    if not MODEL_PATH.exists():
        st.error(f"Model file not found: {MODEL_PATH.name}")
        st.info("Make sure `simple_model.pkl` is present in the app folder.")
        return

    model = load_model(MODEL_PATH)

    st.subheader("Enter property details")
    col1, col2, col3 = st.columns(3)
    with col1:
        area = st.number_input(
            "Area (sq ft)",
            min_value=0.0,
            max_value=10000.0,
            value=1200.0,
            step=50.0,
            format="%.1f",
        )
    with col2:
        bedrooms = st.number_input("Bedrooms", min_value=0, max_value=10, value=0, step=1)
    with col3:
        bathrooms = st.number_input("Bathrooms", min_value=0, max_value=10, value=0, step=1)

    if st.button("Predict Price"):
        features = np.array([[area, bedrooms, bathrooms]], dtype=float)
        prediction = model.predict(features)
        st.success(f"Estimated House Price: ₹ {prediction[0]:,.2f}")
        st.write("---")


if __name__ == "__main__":
    main()