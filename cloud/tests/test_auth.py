# tests/test_auth.py
import pytest
from fastapi import Request, HTTPException
from middleware.auth import validate_camera_token, validate_display_token

def test_valid_camera_token():
    # 模拟请求对象
    class MockRequest:
        def __init__(self, token):
            self.headers = {"x-api-token": token}

    request = MockRequest("camera_token_123")
    result = validate_camera_token(request)
    assert result is True

def test_invalid_camera_token():
    class MockRequest:
        def __init__(self, token):
            self.headers = {"x-api-token": token}

    request = MockRequest("invalid_token")
    with pytest.raises(HTTPException) as exc:
        validate_camera_token(request)
    assert exc.value.status_code == 401
