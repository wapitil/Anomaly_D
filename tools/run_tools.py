import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from urllib import error, request

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from rdk_server.client import local_url_from_config, report_detection
from rdk_server.paths import DATA_DIR

LOCAL_CONFIG = PROJECT_DIR / "rdk_server" / "local_config.json"
CAMERA_URL = "http://100.92.198.62:5011"


def url_is_online(url):
    try:
        with request.urlopen(url, timeout=1):
            return True
    except (error.URLError, TimeoutError, ConnectionError):
        return False


def start_background(command, log_path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log_file:
        return subprocess.Popen(
            command,
            cwd=PROJECT_DIR,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )


def wait_until_online(url, process, timeout=15):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if url_is_online(url):
            return True
        if process.poll() is not None:
            return False
        time.sleep(0.2)
    return False


def stop_process(process, name):
    if process is None or process.poll() is not None:
        return None

    print(f"正在停止{name}...")
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()

    print(f"{name}已停止")
    return None


# 相机预览在后台运行，菜单可以继续选择其它功能。
def start_camera_viewer(camera_process):
    if url_is_online(CAMERA_URL):
        print(f"相机预览已经运行: {CAMERA_URL}")
        return camera_process

    log_path = DATA_DIR / "logs" / "camera_viewer.log"
    if camera_process is None or camera_process.poll() is not None:
        command = [sys.executable, str(PROJECT_DIR / "camera" / "01_app.py")]
        camera_process = start_background(command, log_path)

    if wait_until_online(CAMERA_URL, camera_process):
        print(f"相机预览已启动: {CAMERA_URL}")
    else:
        print(f"相机预览启动失败，请查看日志: {log_path}")

    return camera_process


# 拍照独占摄像头，开始前先停止由本菜单启动的相机预览。
def run_capture(camera_process):
    if url_is_online(CAMERA_URL):
        if camera_process is None or camera_process.poll() is not None:
            print("相机预览由其它方式启动，请先停止后再拍照")
            return camera_process
        camera_process = stop_process(camera_process, "相机预览")

    command = [sys.executable, "-m", "camera.02_cap_images"]
    print("开始运行拍照程序，按 Ctrl+C 可以停止并返回菜单")
    try:
        result = subprocess.run(command, cwd=PROJECT_DIR)
        print(f"拍照程序已结束，退出码: {result.returncode}")
    except KeyboardInterrupt:
        print("拍照程序已停止")

    return camera_process


# RDK Server 独立运行，不再经过 main.py。
def start_rdk_server(server_process, local_url):
    status_url = local_url + "/api/local/status"
    if url_is_online(status_url):
        print(f"RDK Server 已经运行: {local_url}")
        return server_process, True

    log_path = DATA_DIR / "logs" / "rdk_server.log"
    if server_process is None or server_process.poll() is not None:
        command = [
            sys.executable,
            "-m",
            "rdk_server.server",
            "--config",
            str(LOCAL_CONFIG),
        ]
        server_process = start_background(command, log_path)

    if wait_until_online(status_url, server_process, timeout=30):
        print(f"RDK Server 已启动: {local_url}")
        return server_process, True

    print(f"RDK Server 启动失败，请查看日志: {log_path}")
    return server_process, False


# 上报前自动保证 RDK Server 在线。
def report_test_defect(server_process, local_url):
    server_process, ready = start_rdk_server(server_process, local_url)
    if not ready:
        return server_process

    with request.urlopen(local_url + "/api/local/status", timeout=2) as response:
        status = json.loads(response.read().decode("utf-8"))
    print(f"当前设备: {status['device_code']}")

    defect_name = input("缺陷名称 [scratch]: ").strip() or "scratch"
    image_input = input("图片路径 [rdk_server/0130.jpg]: ").strip()
    image_path = Path(image_input or "rdk_server/0130.jpg")
    if not image_path.is_absolute():
        image_path = PROJECT_DIR / image_path

    if not image_path.is_file():
        print(f"图片不存在: {image_path}")
        return server_process

    try:
        result = report_detection(
            defect_name,
            local_url=local_url,
            image_path=str(image_path),
            defects=[],
        )
    except RuntimeError as exc:
        print(f"上报失败: {exc}")
        return server_process

    print("上报结果:")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return server_process


def show_status(camera_process, server_process, local_url):
    camera_online = url_is_online(CAMERA_URL)
    server_online = url_is_online(local_url + "/api/local/status")

    print("\n当前状态")
    print(f"相机预览: {'运行中' if camera_online else '已停止'}")
    print(f"RDK Server: {'运行中' if server_online else '已停止'}")

    if camera_online and (camera_process is None or camera_process.poll() is not None):
        print("相机预览不是由本次菜单启动")
    if server_online and (server_process is None or server_process.poll() is not None):
        print("RDK Server 不是由本次菜单启动")


def print_menu():
    print(
        """
华虹 RDK 测试工具
==============================
1. 启动/停止相机预览
2. 开始拍照
3. 启动/停止 RDK Server
4. 上报测试缺陷
5. 查看运行状态
0. 退出
=============================="""
    )


def main():
    if not LOCAL_CONFIG.is_file():
        print(f"找不到配置文件: {LOCAL_CONFIG}", file=sys.stderr)
        return 1

    local_url = local_url_from_config(LOCAL_CONFIG)
    camera_process = None
    server_process = None

    try:
        while True:
            print_menu()
            choice = input("请选择: ").strip()

            if choice == "1":
                if url_is_online(CAMERA_URL):
                    if camera_process is None or camera_process.poll() is not None:
                        print("相机预览由其它方式启动，本菜单不会停止它")
                    else:
                        camera_process = stop_process(camera_process, "相机预览")
                else:
                    camera_process = start_camera_viewer(camera_process)

            elif choice == "2":
                camera_process = run_capture(camera_process)

            elif choice == "3":
                status_url = local_url + "/api/local/status"
                if url_is_online(status_url):
                    if server_process is None or server_process.poll() is not None:
                        print("RDK Server 由其它方式启动，本菜单不会停止它")
                    else:
                        server_process = stop_process(server_process, "RDK Server")
                else:
                    server_process, _ = start_rdk_server(server_process, local_url)

            elif choice == "4":
                server_process = report_test_defect(server_process, local_url)

            elif choice == "5":
                show_status(camera_process, server_process, local_url)

            elif choice == "0":
                break

            else:
                print("请输入 0 到 5")

    except (KeyboardInterrupt, EOFError):
        print("\n退出测试工具")
    finally:
        camera_process = stop_process(camera_process, "相机预览")
        server_process = stop_process(server_process, "RDK Server")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
