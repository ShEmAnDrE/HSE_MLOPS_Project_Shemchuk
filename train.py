import os
import pickle
from pathlib import Path
from tempfile import TemporaryDirectory

import boto3
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


NUMERIC_COLUMNS = [
    "latitude", "longitude", "accommodates", "bathrooms",
    "bedrooms", "beds", "minimum_nights",
]
CATEGORICAL_COLUMNS = ["neighbourhood_cleansed", "property_type", "room_type"]
FEATURE_COLUMNS = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS


def load_listings():
    s3 = boto3.client(
        "s3",
        endpoint_url=os.getenv("S3_ENDPOINT_URL", "https://storage.yandexcloud.net"),
        region_name=os.getenv("AWS_DEFAULT_REGION", "ru-central1"),
    )
    response = s3.get_object(
        Bucket=os.getenv("S3_BUCKET", "mlops26-course-bucket"),
        Key=os.getenv("S3_KEY", "prepared/listings.csv"),
    )
    with response["Body"] as body:
        return pd.read_csv(body, parse_dates=["snapshot_date"])


def split_listings(listings):
    train_date, validation_date, test_date = sorted(listings["snapshot_date"].unique())
    first_listings = listings.sort_values("snapshot_date").drop_duplicates("listing_id")

    train = first_listings[first_listings["snapshot_date"] == train_date]
    validation = first_listings[first_listings["snapshot_date"] == validation_date]
    test = first_listings[first_listings["snapshot_date"] == test_date]
    return train, validation, test


def build_pipeline():
    preprocessor = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), NUMERIC_COLUMNS),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_COLUMNS),
    ])
    model = TransformedTargetRegressor(
        regressor=RandomForestRegressor(
            n_estimators=80, max_depth=16, min_samples_leaf=4, random_state=42,
        ),
        func=np.log1p,
        inverse_func=np.expm1,
    )
    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])


def save_pipeline(pipeline, model_path):
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=model_path.parent) as temp_dir:
        temp_path = Path(temp_dir) / model_path.name
        with temp_path.open("wb") as file:
            pickle.dump(pipeline, file, protocol=pickle.HIGHEST_PROTOCOL)
        temp_path.replace(model_path)


def main():
    listings = load_listings()
    train, validation, test = split_listings(listings)
    print(f"Train: {len(train)}, validation: {len(validation)}, test: {len(test)}")

    pipeline = build_pipeline()
    pipeline.fit(train[FEATURE_COLUMNS], train["price"])

    for name, split in [("Validation", validation), ("Test", test)]:
        predictions = pipeline.predict(split[FEATURE_COLUMNS])
        mae = mean_absolute_error(split["price"], predictions)
        rmse = root_mean_squared_error(split["price"], predictions)
        print(f"{name}: MAE {mae:.2f} GBP, RMSE {rmse:.2f} GBP")

    model_path = Path(os.getenv("MODEL_PATH", "artifacts/model.pkl"))
    save_pipeline(pipeline, model_path)
    print(f"Модель сохранена в {model_path}")


if __name__ == "__main__":
    main()
