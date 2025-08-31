
from fastapi import FastAPI
import joblib, pandas as pd
from .schemas import HouseFeatures
from .utils import ARTIFACTS_DIR

app = FastAPI(title="AI House Price Predictor")

MODEL_PATH = ARTIFACTS_DIR / "model.joblib"

@app.on_event('startup')
def load_model():
    global model
    if MODEL_PATH.exists():
        model = joblib.load(MODEL_PATH)
    else:
        model = None

@app.get('/health')
def health():
    return {'status':'ok', 'model_loaded': bool(model)}

@app.post('/predict')
def predict(h: HouseFeatures):
    if model is None:
        return {'error':'Model not loaded. Train first.'}
    df = pd.DataFrame([h.dict()])
    pred = float(model.predict(df)[0])
    return {'prediction': pred}
