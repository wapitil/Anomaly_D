import pytest
from fastapi.testclient import TestClient
from main import app
from config import Config

TEST_IMAGE_BASE64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8DwHwAFBQIAX8jx0gAAAABJRU5ErkJggg=="

client = TestClient(app)

def test_report_defect_success():
    headers = {"x-api-token": Config.CAMERA_TOKENS[0]}
    payload = {
        "deviceID": "DISPLAY_001",
        "imageBase64": TEST_IMAGE_BASE64,
        "defectName": "划痕"
    }

    response = client.post("/api/defect", json=payload, headers=headers)

    assert response.status_code == 200
    data = response.json()
    assert data["code"] == 0
    assert "imageUrl" in data["data"]

def test_report_defect_invalid_token():
    headers = {"x-api-token": "invalid_token"}
    payload = {
        "deviceID": "DISPLAY_001",
        "imageBase64": TEST_IMAGE_BASE64,
        "defectName": "划痕"
    }

    response = client.post("/api/defect", json=payload, headers=headers)

    assert response.status_code == 401
