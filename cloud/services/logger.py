import json
import logging
from logging.handlers import RotatingFileHandler
from datetime import datetime, timedelta
from config import Config

class DefectLogger:
    def __init__(self):
        self.logger = logging.getLogger("defect")
        self.logger.setLevel(logging.INFO)

        # 避免重复添加 handler
        if not self.logger.handlers:
            handler = RotatingFileHandler(
                Config.LOG_FILE,
                maxBytes=Config.LOG_MAX_BYTES,
                backupCount=Config.LOG_BACKUP_COUNT,
                encoding="utf-8"
            )
            handler.setFormatter(logging.Formatter('%(message)s'))
            self.logger.addHandler(handler)

    def log_defect(self, device_id: str, defect_name: str, severity: str, image_url: str):
        # 使用中国时间 (UTC+8)
        china_time = datetime.utcnow() + timedelta(hours=8)
        entry = {
            "time": china_time.strftime("%Y-%m-%d %H:%M:%S"),
            "deviceID": device_id,
            "defectName": defect_name,
            "severity": severity,
            "imageUrl": image_url
        }
        self.logger.info(json.dumps(entry, ensure_ascii=False))

# 单例
_logger_instance = None

def get_logger():
    global _logger_instance
    if _logger_instance is None:
        _logger_instance = DefectLogger()
    return _logger_instance
