import base64
import re
from pathlib import Path
from datetime import datetime
from config import Config

class ImageService:
    def __init__(self):
        # 使用相对路径，自动适配当前访问地址（IP/域名/localhost）
        self.base_url = ""

    def _sanitize_device_id(self, device_id: str) -> str:
        """清理设备 ID，移除路径分隔符和特殊字符"""
        # 只保留字母、数字、下划线和连字符
        return re.sub(r'[^\w\-]', '_', device_id)

    def save_base64_image(self, device_id: str, image_base64: str) -> str:
        """保存 base64 图像并返回 URL"""
        try:
            # 清理设备 ID 以防止路径遍历攻击
            safe_device_id = self._sanitize_device_id(device_id)

            # 解码 base64
            image_data = base64.b64decode(image_base64)

            # 确保 IMAGE_DIR 存在
            Config.IMAGE_DIR.mkdir(parents=True, exist_ok=True)

            # 生成文件名: deviceID_timestamp.jpg
            timestamp = datetime.utcnow().strftime("%Y%m%d%H%M%S")
            filename = f"{safe_device_id}_{timestamp}.jpg"
            filepath = Config.IMAGE_DIR / filename

            # 保存文件
            filepath.write_bytes(image_data)

            return f"{self.base_url}/images/{filename}"
        except (base64.binascii.Error, ValueError, OSError) as e:
            raise ValueError(f"Invalid base64 image: {str(e)}")

# 单例
_image_service_instance = None

def get_image_service():
    global _image_service_instance
    if _image_service_instance is None:
        _image_service_instance = ImageService()
    return _image_service_instance
