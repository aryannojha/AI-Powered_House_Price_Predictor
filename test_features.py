
import pandas as pd
from src.house_price.features import split_xy, NUMERICAL, CATEGORICAL, TARGET

def test_split_xy():
    df = pd.DataFrame({
        "area_sqft":[1000],
        "bedrooms":[2],
        "bathrooms":[1],
        "year_built":[1990],
        "lot_size":[3000],
        "stories":[1],
        "location":["suburb"],
        "has_garage":["yes"],
        "has_pool":["no"],
        "near_school":["yes"],
        "price":[250.0]
    })
    X,y = split_xy(df)
    assert list(X.columns) == NUMERICAL + CATEGORICAL
    assert y.iloc[0] == 250.0
