import asyncio
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi import WebSocket, Query
from api.defect import router as defect_router
from websocket.display import websocket_display
from websocket.manager import get_manager
from services.database import get_database_service
from config import Config

manager = get_manager()

Config.init_dirs()
# 初始化数据库
get_database_service()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 启动时执行
    asyncio.create_task(heartbeat_checker())
    yield
    # 关闭时执行（如有需要）


app = FastAPI(title="Defect Relay Server", lifespan=lifespan)

# 静态文件服务
from pathlib import Path
static_dir = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")
app.mount("/images", StaticFiles(directory=str(Config.IMAGE_DIR)), name="images")

# 前端页面重定向
@app.get("/")
async def root():
    from fastapi.responses import RedirectResponse
    return RedirectResponse(url="/static/history.html")

# 路由
app.include_router(defect_router)

# WebSocket
@app.websocket("/ws/display")
async def ws_display(websocket: WebSocket, token: str = Query(...)):
    await websocket_display(websocket, token)

@app.get("/health")
async def health():
    return {"status": "ok"}

async def heartbeat_checker():
    """定期检查并清理超时连接"""
    while True:
        await asyncio.sleep(30)  # 每 30 秒检查一次
        current_time = asyncio.get_event_loop().time()
        timeout_devices = []

        for device_id, last_time in manager._last_heartbeat.items():
            if current_time - last_time > Config.HEARTBEAT_TIMEOUT:
                timeout_devices.append(device_id)

        for device_id in timeout_devices:
            ws = manager.get_connection(device_id)
            if ws:
                await ws.close(code=4002, reason="Heartbeat timeout")
            manager.remove(device_id)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=Config.HOST, port=Config.PORT)
