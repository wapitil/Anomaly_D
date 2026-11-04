# middleware/auth.py
from fastapi import Request, HTTPException
from config import Config

def validate_camera_token(request: Request) -> bool:
    """验证摄像头 Token"""
    token = request.headers.get("x-api-token")
    if token not in Config.CAMERA_TOKENS:
        raise HTTPException(status_code=401, detail="Invalid camera token")
    return True

def validate_display_token(token: str) -> bool:
    """验证七寸屏 Token（用于 WebSocket）"""
    if token not in Config.DISPLAY_TOKENS:
        raise HTTPException(status_code=401, detail="Invalid display token")
    return True
