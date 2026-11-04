from collections import deque, defaultdict
from typing import Dict, List, Any
from config import Config

class OfflineQueue:
    def __init__(self, max_size: int = None):
        self.max_size = max_size or Config.QUEUE_SIZE
        self._queues: Dict[str, deque] = defaultdict(lambda: deque(maxlen=self.max_size))

    def add(self, device_id: str, message: dict) -> bool:
        """添加消息到队列"""
        self._queues[device_id].append(message)
        return True

    def get_and_clear(self, device_id: str) -> List[dict]:
        """获取并清空队列"""
        messages = list(self._queues[device_id])
        self._queues[device_id].clear()
        return messages

    def has_pending(self, device_id: str) -> bool:
        """检查是否有待处理消息"""
        return len(self._queues[device_id]) > 0

# 单例
_queue_instance = None

def get_queue():
    global _queue_instance
    if _queue_instance is None:
        _queue_instance = OfflineQueue()
    return _queue_instance
