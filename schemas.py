
from pydantic import BaseModel, Field
from typing import Literal

class HouseFeatures(BaseModel):
    area_sqft: float = Field(..., gt=0)
    bedrooms: int = Field(..., ge=0)
    bathrooms: int = Field(..., ge=0)
    location: Literal["downtown","suburb","rural"]
    year_built: int = Field(..., ge=1800, le=2050)
    has_garage: Literal["yes","no"]
    has_pool: Literal["yes","no"]
    lot_size: float = Field(..., ge=0)
    stories: int = Field(..., ge=1)
    near_school: Literal["yes","no"]
