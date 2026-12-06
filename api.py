import os
import pickle
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, FiniteFloat


class Listing(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    latitude: FiniteFloat
    longitude: FiniteFloat
    accommodates: int
    bathrooms: Optional[FiniteFloat] = None
    bedrooms: Optional[FiniteFloat] = None
    beds: Optional[FiniteFloat] = None
    minimum_nights: Optional[FiniteFloat] = None
    neighbourhood_cleansed: str
    property_type: str
    room_type: str


class Prediction(BaseModel):
    price_gbp: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = Path(os.getenv("MODEL_PATH", "artifacts/model.pkl"))
    with model_path.open("rb") as file:
        app.state.pipeline = pickle.load(file)
    yield


app = FastAPI(title="London Airbnb Price API", lifespan=lifespan)


@app.post("/predict")
def predict(listing: Listing, request: Request) -> Prediction:
    features = pd.DataFrame([listing.model_dump()])
    price = request.app.state.pipeline.predict(features)[0]
    return Prediction(price_gbp=float(price))
