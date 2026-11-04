"""
摄像头模拟器
模拟摄像头设备定期上报瑕疵信息到服务器
"""

import asyncio
import argparse
import base64
import json
import random
import time
from pathlib import Path
from datetime import datetime
from typing import Optional

import httpx


class CameraSimulator:
    """摄像头设备模拟器"""

    # 瑕疵类型和严重程度
    DEFECT_NAMES = ["划痕", "污渍", "气泡", "裂纹", "凹陷", "凸起", "色差", "异物"]
    SEVERITY_LEVELS = ["low", "medium", "high"]

    def __init__(
        self,
        target_device_id: str,
        api_token: str,
        server_url: str = "http://localhost:8000",
        interval: float = 5.0,
        image_dir: Optional[str] = None
    ):
        self.target_device_id = target_device_id
        self.api_token = api_token
        self.server_url = server_url.rstrip("/")
        self.interval = interval
        self.image_dir = image_dir
        self.running = False

    async def start(self):
        """启动模拟器，定期上报瑕疵"""
        print(f"[摄像头] 🎯 目标设备: {self.target_device_id}")
        print(f"[摄像头] 📡 服务器: {self.server_url}")
        print(f"[摄像头] ⏱️  上报间隔: {self.interval}秒")
        print(f"[摄像头] 🔑 Token: {self.api_token[:15]}...")
        print()

        headers = {
            "Content-Type": "application/json",
            "X-API-Token": self.api_token
        }

        self.running = True

        async with httpx.AsyncClient() as client:
            # 先检查服务器健康状态
            try:
                response = await client.get(f"{self.server_url}/health", timeout=5.0)
                if response.status_code == 200:
                    print(f"[摄像头] ✅ 服务器连接正常\n")
                else:
                    print(f"[摄像头] ⚠️  服务器响应异常: {response.status_code}\n")
            except Exception as e:
                print(f"[摄像头] ❌ 无法连接到服务器: {e}\n")
                return

            report_count = 0

            try:
                while self.running:
                    # 生成瑕疵数据
                    defect_data = self._generate_defect()

                    # 上报瑕疵
                    print(f"[摄像头] 📤 正在上报瑕疵 #{report_count + 1}...")
                    print(f"  设备ID: {defect_data['deviceID']}")
                    print(f"  瑕疵名称: {defect_data['defectName']}")
                    print(f"  严重程度: {defect_data['severity']}")

                    try:
                        response = await client.post(
                            f"{self.server_url}/api/defect",
                            json=defect_data,
                            headers=headers,
                            timeout=10.0
                        )

                        if response.status_code == 200:
                            result = response.json()
                            queued = result.get("data", {}).get("queued", False)
                            image_url = result.get("data", {}).get("imageUrl", "")

                            if queued:
                                print(f"  ✅ 已加入离线队列 (设备离线)")
                            else:
                                print(f"  ✅ 实时推送成功 (设备在线)")

                            print(f"  🖼️  图像: {image_url}")

                        else:
                            print(f"  ❌ 上报失败: {response.status_code}")
                            print(f"  响应: {response.text}")

                    except Exception as e:
                        print(f"  ❌ 上报异常: {e}")

                    report_count += 1
                    print()

                    # 等待下次上报
                    await asyncio.sleep(self.interval)

            except KeyboardInterrupt:
                print(f"\n[摄像头] 用户中断，正在停止...")

        self.running = False
        print(f"[摄像头] 🛑 已停止，共上报 {report_count} 条瑕疵记录")

    def _generate_defect(self) -> dict:
        """生成随机瑕疵数据"""
        defect_name = random.choice(self.DEFECT_NAMES)
        severity = random.choice(self.SEVERITY_LEVELS)

        # 生成时间戳
        timestamp = datetime.utcnow().isoformat() + "Z"

        # 获取图像 base64
        if self.image_dir:
            # 从目录随机选择图像
            image_path = self._get_random_image()
            if image_path:
                image_base64 = self._encode_image(image_path)
            else:
                image_base64 = self._generate_placeholder_image()
        else:
            # 使用占位图像 (1x1 透明 PNG)
            image_base64 = self._generate_placeholder_image()

        return {
            "deviceID": self.target_device_id,
            "imageBase64": image_base64,
            "defectName": defect_name,
            "timestamp": timestamp,
            "severity": severity
        }

    def _get_random_image(self) -> Optional[str]:
        """从图像目录随机选择一张图片"""
        image_dir = Path(self.image_dir)

        if not image_dir.exists():
            return None

        # 支持的图片格式
        extensions = ["*.jpg", "*.jpeg", "*.png", "*.bmp"]
        images = []

        for ext in extensions:
            images.extend(image_dir.glob(ext))

        if not images:
            return None

        return str(random.choice(images))

    def _encode_image(self, image_path: str) -> str:
        """将图像文件编码为 base64"""
        with open(image_path, "rb") as f:
            image_data = f.read()
            return base64.b64encode(image_data).decode("utf-8")

    def _generate_placeholder_image(self) -> str:
        """生成占位图像 (1x1 透明 PNG)"""
        # 1x1 透明 PNG 的 base64
        return "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8DwHwAFBQIAX8jx0gAAAABJRU5ErkJggg=="


async def main():
    parser = argparse.ArgumentParser(
        description="摄像头模拟器 - 模拟摄像头设备定期上报瑕疵",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 默认配置 (上报到 DISPLAY_001)
  python scripts/mock_camera.py

  # 指定目标设备
  python scripts/mock_camera.py --target-device DISPLAY_002

  # 自定义上报间隔 (10秒)
  python scripts/mock_camera.py --interval 10

  # 使用真实图片 (从 images/test 目录)
  python scripts/mock_camera.py --image-dir ./images/test

  # 连接到远程服务器
  python scripts/mock_camera.py --server http://192.168.1.100:8000
        """
    )

    parser.add_argument(
        "--target-device",
        default="DISPLAY_001",
        help="目标七寸屏设备ID (默认: DISPLAY_001)"
    )
    parser.add_argument(
        "--token",
        default="camera_token_123",
        help="摄像头API Token"
    )
    parser.add_argument(
        "--server",
        default="http://124.248.69.54:8765",
        help="服务器地址 (默认: http://124.248.69.54:8765)"
    )
    # parser.add_argument(
    #     "--server",
    #     default="http://localhost:8765",
    #     help="服务器地址 (默认: http://localhost:8765)"
    # )
    parser.add_argument(
        "--interval",
        type=float,
        default=5.0,
        help="上报间隔（秒） (默认: 5.0)"
    )
    parser.add_argument(
        "--image-dir",
        help="使用真实图片目录 (不指定则使用占位图)"
    )

    args = parser.parse_args()

    camera = CameraSimulator(
        target_device_id=args.target_device,
        api_token=args.token,
        server_url=args.server,
        interval=args.interval,
        image_dir=args.image_dir
    )

    try:
        await camera.start()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    print("=" * 60)
    print("摄像头模拟器")
    print("=" * 60)
    print()

    asyncio.run(main())
