"""
七寸屏模拟器
模拟七寸屏设备的 WebSocket 连接，接收服务器推送的瑕疵通知
"""

import asyncio
import websockets
import json
import argparse
from datetime import datetime


class DisplaySimulator:
    """七寸屏设备模拟器"""

    def __init__(self, device_id: str, token: str, server_url: str = "ws://localhost:8000/ws/display"):
        self.device_id = device_id
        self.token = token
        self.server_url = f"{server_url}?token={token}"
        self.running = False

    async def connect(self):
        """连接到服务器并处理消息"""
        print(f"[{self.device_id}] 正在连接到 {self.server_url}...")

        try:
            async with websockets.connect(self.server_url) as websocket:
                print(f"[{self.device_id}] ✅ 连接成功")

                self.running = True

                # 启动心跳任务和接收任务
                heartbeat_task = asyncio.create_task(self._send_heartbeat(websocket))
                receive_task = asyncio.create_task(self._receive_messages(websocket))

                # 等待任一任务完成
                await asyncio.gather(heartbeat_task, receive_task)

        except websockets.exceptions.InvalidStatusCode as e:
            print(f"[{self.device_id}] ❌ 连接失败: {e}")
            if e.status_code == 4001:
                print(f"[{self.device_id}] Token 验证失败，请检查 token 是否正确")

        except ConnectionRefusedError:
            print(f"[{self.device_id}] ❌ 连接被拒绝，请确认服务器是否运行")

        except Exception as e:
            print(f"[{self.device_id}] ❌ 连接异常: {e}")

        finally:
            self.running = False
            print(f"[{self.device_id}] 断开连接")

    async def _send_heartbeat(self, websocket):
        """每30秒发送一次心跳"""
        try:
            while self.running:
                heartbeat = {
                    "deviceID": self.device_id,
                    "type": "start",
                    "timestamp": datetime.utcnow().isoformat() + "Z"
                }

                await websocket.send(json.dumps(heartbeat))
                print(f"[{self.device_id}] 💓 发送心跳: {heartbeat['timestamp']}")

                # 等待30秒
                await asyncio.sleep(30)

        except asyncio.CancelledError:
            print(f"[{self.device_id}] 心跳任务已取消")

    async def _receive_messages(self, websocket):
        """接收服务器推送的消息"""
        try:
            while self.running:
                message = await websocket.recv()
                data = json.loads(message)
                self._handle_message(data)

        except websockets.exceptions.ConnectionClosed:
            print(f"[{self.device_id}] 连接已关闭")

        except asyncio.CancelledError:
            print(f"[{self.device_id}] 接收任务已取消")

    def _handle_message(self, data: dict):
        """处理收到的消息"""
        msg_type = data.get("type")

        if msg_type == "defect":
            # 瑕疵通知
            defect_data = data.get("data", {})
            print(f"\n[{self.device_id}] 🚨 收到瑕疵通知:")
            print(f"  瑕疵名称: {defect_data.get('defectName')}")
            print(f"  严重程度: {defect_data.get('severity')}")
            print(f"  图像URL: {defect_data.get('imageUrl')}")
            print(f"  时间戳: {defect_data.get('timestamp')}")
            print()

        elif msg_type == "heartbeat":
            # 心跳响应
            print(f"[{self.device_id}] 💓 心跳响应")

        else:
            print(f"[{self.device_id}] 收到未知消息: {data}")


async def main():
    parser = argparse.ArgumentParser(description="七寸屏设备模拟器")
    parser.add_argument("--device-id", default="DISPLAY_001", help="设备ID (默认: DISPLAY_001)")
    parser.add_argument("--token", default="display_token_001", help="设备Token")
    parser.add_argument("--server", default="ws://124.248.69.54:8765/ws/display", help="服务器WebSocket地址")

    args = parser.parse_args()

    simulator = DisplaySimulator(args.device_id, args.token, args.server)

    try:
        await simulator.connect()
    except KeyboardInterrupt:
        print(f"\n[{simulator.device_id}] 用户中断，正在退出...")


if __name__ == "__main__":
    print("=" * 50)
    print("七寸屏设备模拟器")
    print("=" * 50)
    print()

    asyncio.run(main())
