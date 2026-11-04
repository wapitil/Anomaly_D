# config.example.py
from pathlib import Path

class Config:
    HOST = "0.0.0.0"
    PORT = 8000

    # 修改为实际的 API Tokens
    CAMERA_TOKENS = ["your_camera_token_here"]
    DISPLAY_TOKENS = ["your_display_token_here"]

    QUEUE_SIZE = 10
    HEARTBEAT_TIMEOUT = 90

    BASE_DIR = Path(__file__).parent
    IMAGE_DIR = BASE_DIR / "images"
    LOG_DIR = BASE_DIR / "logs"
    LOG_FILE = LOG_DIR / "defects.log"

    LOG_MAX_BYTES = 10 * 1024 * 1024
    LOG_BACKUP_COUNT = 5

    @classmethod
    def init_dirs(cls):
        cls.IMAGE_DIR.mkdir(exist_ok=True)
        cls.LOG_DIR.mkdir(exist_ok=True)
