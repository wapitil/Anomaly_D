import pytest
from websocket.manager import ConnectionManager

def test_register_and_get_connection():
    manager = ConnectionManager()

    # 模拟 WebSocket
    class MockWebSocket:
        pass

    ws = MockWebSocket()
    manager.register("DISPLAY_001", ws)

    assert manager.get_connection("DISPLAY_001") is ws
    assert manager.is_connected("DISPLAY_001") is True

def test_remove_connection():
    manager = ConnectionManager()

    class MockWebSocket:
        pass

    ws = MockWebSocket()
    manager.register("DISPLAY_001", ws)
    manager.remove("DISPLAY_001")

    assert manager.get_connection("DISPLAY_001") is None
    assert manager.is_connected("DISPLAY_001") is False
