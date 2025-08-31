
from typing import List, Tuple
import pandas as pd

NUMERICAL = [
    "area_sqft", "bedrooms", "bathrooms", "year_built", "lot_size", "stories"
]

CATEGORICAL = [
    "location", "has_garage", "has_pool", "near_school"
]

TARGET = "price"

ALL_COLUMNS = NUMERICAL + CATEGORICAL + [TARGET]

def split_xy(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    X = df[NUMERICAL + CATEGORICAL].copy()
    y = df[TARGET].copy()
    return X, y
