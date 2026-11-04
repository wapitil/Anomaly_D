import pytest
from services.queue import OfflineQueue

def test_add_and_get_messages():
    queue = OfflineQueue(max_size=3)

    queue.add("DISPLAY_001", {"defect": "A"})
    queue.add("DISPLAY_001", {"defect": "B"})
    queue.add("DISPLAY_001", {"defect": "C"})

    messages = queue.get_and_clear("DISPLAY_001")
    assert len(messages) == 3
    assert messages[0]["defect"] == "A"

    # 再次获取应为空
    messages = queue.get_and_clear("DISPLAY_001")
    assert len(messages) == 0

def test_queue_max_size():
    queue = OfflineQueue(max_size=2)

    queue.add("DISPLAY_001", {"defect": "A"})
    queue.add("DISPLAY_001", {"defect": "B"})
    queue.add("DISPLAY_001", {"defect": "C"})  # 超出，A 应被移除

    messages = queue.get_and_clear("DISPLAY_001")
    assert len(messages) == 2
    assert messages[0]["defect"] == "B"
    assert messages[1]["defect"] == "C"
