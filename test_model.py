
import pandas as pd
from src.house_price.model import train_eval

def test_train_eval_runs():
    df = pd.read_csv("src/data/houses.csv")
    model, rmse = train_eval(df)
    assert hasattr(model, "predict")
