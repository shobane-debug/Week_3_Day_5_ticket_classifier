import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # context manager runs the startup (model load)
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_valid(client):
    r = client.post("/predict", json={"text": "I was charged twice"})
    assert r.status_code == 200
    body = r.json()
    assert body["category"] == "Billing"
    assert body["priority"] in {"High", "Medium", "Low"}
    assert 0.0 <= body["confidence"] <= 1.0


@pytest.mark.parametrize("payload", [{"text": ""}, {"text": "   "}, {}, {"text": 123456}, {"text": "x" * 5001}])
def test_predict_invalid_returns_422(client, payload):
    assert client.post("/predict", json=payload).status_code == 422


def test_predict_is_case_and_whitespace_robust(client):
    a = client.post("/predict", json={"text": "  MY APP CRASHES ON OPEN  "}).json()
    b = client.post("/predict", json={"text": "my app crashes on open"}).json()
    assert a["category"] == b["category"] == "Technical"


def test_predict_batch(client):
    r = client.post("/predict-batch", json={"tickets": [{"text": "I forgot my password"},
                                                        {"text": "my package never arrived"}]})
    assert r.status_code == 200
    assert r.json()["count"] == 2
    assert [p["category"] for p in r.json()["predictions"]] == ["Account", "Shipping"]


def test_predict_batch_rejects_empty_list(client):
    assert client.post("/predict-batch", json={"tickets": []}).status_code == 422


def test_model_loaded_once_at_startup(client):
    first = client.app.state.backend
    client.post("/predict", json={"text": "hello"})
    assert client.app.state.backend is first
