from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_health_endpoint():
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"

def test_unloaded_dataset_status():
    response = client.get("/api/dataset/status")
    assert response.status_code == 200
    assert response.json()["available"] is False
