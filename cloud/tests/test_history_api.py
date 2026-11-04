import pytest
from fastapi.testclient import TestClient
from main import app

client = TestClient(app)

def test_get_history():
    response = client.get("/api/defects/history?deviceID=DISPLAY_001&page=1&pageSize=10")

    assert response.status_code == 200
    data = response.json()
    assert data["code"] == 0
    assert "records" in data["data"]
