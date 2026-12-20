import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api import app


@pytest.fixture
def client(monkeypatch, model_path):
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    with TestClient(app) as test_client:
        yield test_client


def test_predict_returns_price_from_loaded_model(client, fitted_pipeline, listing):
    payload = {**listing, "bedrooms": None, "property_type": "Unseen property type"}
    expected = fitted_pipeline.predict(pd.DataFrame([payload]))[0]

    response = client.post("/predict", json=payload)

    assert response.status_code == 200
    assert response.json() == {"price_gbp": pytest.approx(expected)}


def test_predict_rejects_invalid_accommodates(client, listing):
    response = client.post("/predict", json={**listing, "accommodates": "two"})

    assert response.status_code == 422
    assert ["body", "accommodates"] in [error["loc"] for error in response.json()["detail"]]
