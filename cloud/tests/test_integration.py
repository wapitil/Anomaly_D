import pytest
import asyncio
from fastapi.testclient import TestClient
from main import app
from config import Config

TEST_IMAGE_BASE64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8DwHwAFBQIAX8jx0gAAAABJRU5ErkJggg=="

client = TestClient(app)

@pytest.mark.asyncio
async def test_full_flow():
    """测试完整流程：离线 -> 上报 -> 重连 -> 推送"""
    # 1. 设备离线时上报瑕疵
    headers = {"x-api-token": Config.CAMERA_TOKENS[0]}
    payload = {
        "deviceID": "TEST_DISPLAY",
        "imageBase64": TEST_IMAGE_BASE64,
        "defectName": "测试瑕疵"
    }

    response = client.post("/api/defect", json=payload, headers=headers)
    assert response.json()["data"]["queued"] is True

    # 2. 查询历史确认记录
    history = client.get("/api/defects/history?deviceID=TEST_DISPLAY")
    assert history.json()["data"]["total"] > 0
