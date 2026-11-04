from typing import Dict, Optional
from fastapi import WebSocket
import asyncio

class ConnectionManager:
    def __init__(self):
        self._connections: Dict[str, WebSocket] = {}
        self._last_heartbeat: Dict[str, float] = {}

    def register(self, device_id: str, websocket: WebSocket):
        """注册设备连接"""
        self._connections[device_id] = websocket
        self._last_heartbeat[device_id] = asyncio.get_event_loop().time()

    def remove(self, device_id: str):
        """移除设备连接"""
        self._connections.pop(device_id, None)
        self._last_heartbeat.pop(device_id, None)

    def get_connection(self, device_id: str) -> Optional[WebSocket]:
        """获取设备连接"""
        return self._connections.get(device_id)

    def is_connected(self, device_id: str) -> bool:
        """检查设备是否在线"""
        return device_id in self._connections

    def update_heartbeat(self, device_id: str):
        """更新心跳时间"""
        if device_id in self._last_heartbeat:
            self._last_heartbeat[device_id] = asyncio.get_event_loop().time()

    async def send_to_device(self, device_id: str, message: dict) -> bool:
        """发送消息到指定设备"""
        ws = self.get_connection(device_id)
        if ws:
            try:
                await ws.send_json(message)
                return True
            except:
                self.remove(device_id)
        return False

    async def broadcast(self, message: dict):
        """广播消息到所有连接"""
        for device_id in list(self._connections.keys()):
            await self.send_to_device(device_id, message)

# 单例
_manager_instance = None

def get_manager():
    global _manager_instance
    if _manager_instance is None:
        _manager_instance = ConnectionManager()
    return _manager_instance
