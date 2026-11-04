import pytest
import json
from pathlib import Path
from services.logger import DefectLogger
from config import Config

@pytest.fixture(autouse=True)
def cleanup_log():
    # Clean up before test to prevent accumulation
    if Config.LOG_FILE.exists():
        try:
            Config.LOG_FILE.unlink()
        except PermissionError:
            pass
    yield
    if Config.LOG_FILE.exists():
        try:
            Config.LOG_FILE.unlink()
        except PermissionError:
            pass

def test_log_defect():
    logger = DefectLogger()
    logger.log_defect("DISPLAY_001", "划痕", "high", "http://example.com/img.jpg")

    assert Config.LOG_FILE.exists()
    content = Config.LOG_FILE.read_text(encoding="utf-8")
    # Read the last line (most recent log entry)
    last_line = content.strip().split('\n')[-1]
    log_entry = json.loads(last_line)

    assert log_entry["deviceID"] == "DISPLAY_001"
    assert log_entry["defectName"] == "划痕"
    assert log_entry["severity"] == "high"
