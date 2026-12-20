import pandas as pd
import pytest

from train import FEATURE_COLUMNS, build_pipeline, save_pipeline, split_listings


@pytest.fixture
def listing():
    return {
        "latitude": 51.50,
        "longitude": -0.12,
        "accommodates": 2,
        "bathrooms": 1.0,
        "bedrooms": 1.0,
        "beds": 1.0,
        "minimum_nights": 2.0,
        "neighbourhood_cleansed": "Westminster",
        "property_type": "Entire rental unit",
        "room_type": "Entire home/apt",
    }


@pytest.fixture
def listings(listing):
    rows = [
        (4, "2026-09-17", 2.0, 180.0),
        (1, "2026-06-19", 2.0, 140.0),
        (1, "2026-03-21", 1.0, 100.0),
        (3, "2026-06-19", 2.0, 160.0),
        (2, "2026-03-21", 3.0, 200.0),
    ]
    frame = pd.DataFrame([
        {
            **listing,
            "listing_id": listing_id,
            "snapshot_date": snapshot_date,
            "bedrooms": bedrooms,
            "price": price,
        }
        for listing_id, snapshot_date, bedrooms, price in rows
    ])
    frame["snapshot_date"] = pd.to_datetime(frame["snapshot_date"])
    return frame


@pytest.fixture
def fitted_pipeline(listings):
    train, _, _ = split_listings(listings)
    pipeline = build_pipeline().set_params(
        model__regressor__n_estimators=5,
        model__regressor__min_samples_leaf=1,
    )
    return pipeline.fit(train[FEATURE_COLUMNS], train["price"])


@pytest.fixture
def model_path(tmp_path, fitted_pipeline):
    path = tmp_path / "artifacts" / "model.pkl"
    save_pipeline(fitted_pipeline, path)
    return path
