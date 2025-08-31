
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from xgboost import XGBRegressor
from typing import Tuple
import pandas as pd

from .features import NUMERICAL, CATEGORICAL

def build_pipeline(random_state: int = 42) -> Pipeline:
    numeric = Pipeline([("scaler", StandardScaler())])
    cat = Pipeline([("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    pre = ColumnTransformer([("num", numeric, NUMERICAL), ("cat", cat, CATEGORICAL)])
    model = XGBRegressor(n_estimators=200, random_state=random_state, verbosity=0)
    pipe = Pipeline([("pre", pre), ("model", model)])
    return pipe

def train_eval(df: pd.DataFrame, random_state: int = 42) -> Tuple[Pipeline, float]:
    X = df[NUMERICAL + CATEGORICAL].copy()
    y = df["price"].copy()
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=random_state)
    pipe = build_pipeline(random_state=random_state)
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_val)
    rmse = mean_squared_error(y_val, preds, squared=False)
    return pipe, rmse
