
import streamlit as st
import joblib, pandas as pd
from .schemas import HouseFeatures
from .utils import ARTIFACTS_DIR

st.set_page_config(page_title="AI House Price Predictor", page_icon="🏠")
st.title("🏠 AI-Powered House Price Predictor")
st.write("Fill the form and predict house price. (Model expects price in same units as dataset)")

MODEL_PATH = ARTIFACTS_DIR / "model.joblib"

@st.cache_resource
def load_model():
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    return None

model = load_model()

with st.form("form"):
    area_sqft = st.number_input("Area (sqft)", min_value=100.0, max_value=20000.0, value=1200.0, step=50.0)
    bedrooms = st.number_input("Bedrooms", min_value=0, max_value=10, value=3, step=1)
    bathrooms = st.number_input("Bathrooms", min_value=0, max_value=10, value=2, step=1)
    location = st.selectbox("Location", ["downtown","suburb","rural"])
    year_built = st.number_input("Year Built", min_value=1800, max_value=2050, value=2005, step=1)
    has_garage = st.selectbox("Has Garage", ["yes","no"])
    has_pool = st.selectbox("Has Pool", ["yes","no"])
    lot_size = st.number_input("Lot Size (sqft)", min_value=100.0, max_value=100000.0, value=5000.0, step=100.0)
    stories = st.number_input("Stories", min_value=1, max_value=10, value=1, step=1)
    near_school = st.selectbox("Near School", ["yes","no"])

    submitted = st.form_submit_button("Predict")

if submitted:
    if model is None:
        st.error("Model not loaded. Run training first.")
    else:
        data = HouseFeatures(
            area_sqft=area_sqft, bedrooms=bedrooms, bathrooms=bathrooms,
            location=location, year_built=year_built, has_garage=has_garage,
            has_pool=has_pool, lot_size=lot_size, stories=stories, near_school=near_school
        ).dict()
        df = pd.DataFrame([data])
        pred = float(model.predict(df)[0])
        st.success(f"Predicted Price: **{pred:.2f}**")
