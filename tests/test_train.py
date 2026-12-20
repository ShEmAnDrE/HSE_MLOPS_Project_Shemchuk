import pickle
from io import BytesIO
from unittest.mock import Mock

import numpy as np
import pandas as pd

from train import FEATURE_COLUMNS, load_listings, split_listings


def test_load_listings_reads_csv_from_s3(monkeypatch, listings):
    body = BytesIO(listings.to_csv(index=False).encode())
    s3 = Mock()
    s3.get_object.return_value = {"Body": body}
    create_client = Mock(return_value=s3)
    monkeypatch.setattr("train.boto3.client", create_client)
    monkeypatch.setenv("S3_ENDPOINT_URL", "https://storage.example.test")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "ru-central1")
    monkeypatch.setenv("S3_BUCKET", "test-bucket")
    monkeypatch.setenv("S3_KEY", "prepared/test-listings.csv")

    result = load_listings()

    create_client.assert_called_once_with(
        "s3", endpoint_url="https://storage.example.test", region_name="ru-central1",
    )
    s3.get_object.assert_called_once_with(Bucket="test-bucket", Key="prepared/test-listings.csv")
    pd.testing.assert_frame_equal(result, listings)


def test_split_listings_keeps_first_snapshot(listings):
    train, validation, test = split_listings(listings)

    assert set(train["listing_id"]) == {1, 2}
    assert validation["listing_id"].tolist() == [3]
    assert test["listing_id"].tolist() == [4]
    assert train.loc[train["listing_id"] == 1, "price"].item() == 100.0
    assert train["snapshot_date"].max() < validation["snapshot_date"].min()
    assert validation["snapshot_date"].max() < test["snapshot_date"].min()


def test_pipeline_handles_missing_numbers_and_unknown_categories(fitted_pipeline, listing):
    features = pd.DataFrame([
        listing,
        {**listing, "bedrooms": None, "property_type": "Unseen property type"},
    ])
    preprocessor = fitted_pipeline.named_steps["preprocessor"]
    transformed = preprocessor.transform(features)
    feature_names = preprocessor.get_feature_names_out().tolist()
    bedrooms_column = feature_names.index("numeric__bedrooms")
    property_column = feature_names.index(f"categorical__property_type_{listing['property_type']}")

    assert transformed.shape == (len(features), len(FEATURE_COLUMNS))
    assert np.isfinite(transformed).all()
    assert transformed[1, bedrooms_column] == 2.0
    assert transformed[:, property_column].tolist() == [1.0, 0.0]

    predictions = fitted_pipeline.predict(features)
    assert predictions.shape == (len(features),)
    assert np.isfinite(predictions).all()


def test_saved_pipeline_preserves_predictions(model_path, fitted_pipeline, listings):
    features = listings[FEATURE_COLUMNS]
    expected = fitted_pipeline.predict(features)

    with model_path.open("rb") as file:
        loaded_pipeline = pickle.load(file)

    np.testing.assert_array_equal(loaded_pipeline.predict(features), expected)
