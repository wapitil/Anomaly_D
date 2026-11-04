import pytest
import base64
from pathlib import Path
from services.image import ImageService
from config import Config

# 1x1 红色 PNG 的 base64
TEST_IMAGE_BASE64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8DwHwAFBQIAX8jx0gAAAABJRU5ErkJggg=="

@pytest.fixture(autouse=True)
def cleanup_images():
    yield
    for f in Config.IMAGE_DIR.glob("*.jpg"):
        f.unlink()

def test_save_image():
    service = ImageService()
    url = service.save_base64_image("DISPLAY_001", TEST_IMAGE_BASE64)

    assert url.startswith("http://")
    assert "/images/" in url
    assert "DISPLAY_001" in url

    # 验证文件存在
    filename = url.split("/")[-1]
    filepath = Config.IMAGE_DIR / filename
    assert filepath.exists()
