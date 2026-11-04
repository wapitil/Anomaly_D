import logging
from fastapi import WebSocket, WebSocketDisconnect
from websocket.manager import get_manager
from middleware.auth import validate_display_token
from services.queue import get_queue

logger = logging.getLogger("websocket")
manager = get_manager()
queue = get_queue()

async def websocket_display(
    websocket: WebSocket,
    token: str,
) -> None:
    """七寸屏 WebSocket 连接端点"""
    try:
        validate_display_token(token)
    except ValueError:
        await websocket.close(code=4001, reason="Invalid token")
        return

    await websocket.accept()

    # 获取设备 ID（从客户端发送的第一个消息获取）
    device_id: str | None = None

    try:
        # 等待第一个消息获取 deviceID
        init_data = await websocket.receive_json()
        device_id = init_data.get("deviceID")

        if not device_id:
            await websocket.close(code=4002, reason="Missing deviceID")
            return

        # 注册连接
        manager.register(device_id, websocket)

        # 发送离线队列消息
        if queue.has_pending(device_id):
            pending = queue.get_and_clear(device_id)
            for msg in pending:
                await websocket.send_json({"type": "defect", "data": msg})

        # 回复初始化消息
        await websocket.send_json(init_data)

        # 消息循环
        while True:
            data = await websocket.receive_json()

            # 处理心跳
            if "deviceID" in data and "type" in data:
                device_id = data["deviceID"]
                manager.update_heartbeat(device_id)
                # 回复心跳
                await websocket.send_json(data)

    except WebSocketDisconnect:
        if device_id:
            manager.remove(device_id)
    except Exception as e:
        logger.error(f"WebSocket error for device {device_id}: {e}", exc_info=True)
        if device_id:
            manager.remove(device_id)
