import logging
from pathlib import Path
from queue import Empty, Queue

from hardware.device import alarm_off, alarm_on, check_all_device
from rdk_server.client import local_url_from_config, report_detection
from rdk_server.server import start_local_server_in_background
from vision.detect import DEFECT_NAME, VisionDetector
from vision.patchcore import build_normal_bank
from vision.train import NormalSampleRecorder

logger = logging.getLogger(__name__)
PROJECT_DIR = Path(__file__).resolve().parent
LOCAL_CONFIG_PATH = PROJECT_DIR / "rdk_server" / "local_config.json"
NORMAL_IMAGES_DIR = PROJECT_DIR / "data" / "normal_images"
DEFECT_IMAGES_DIR = PROJECT_DIR / "data" / "defect_images"
MEMORY_BANK_PATH = PROJECT_DIR / "models" / "current_memory_bank.npz"


def setup_logging():
    """设置主程序及后台线程使用的日志格式。"""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def start_detector_if_ready():
    """正常特征库可用时启动检测器。

    成功时返回已经加载 normal bank、BPU 模型并打开摄像头的检测器。没有
    normal bank 或启动失败时返回 ``None``，同时释放已经打开的资源。主程序不会
    因此退出，仍可继续接收学习、停机和复机事件。
    """
    if not MEMORY_BANK_PATH.exists():
        logger.warning("未找到正常特征，暂不启动检测: %s", MEMORY_BANK_PATH)
        return None

    detector = VisionDetector(
        memory_bank_path=MEMORY_BANK_PATH,
        defect_images_dir=DEFECT_IMAGES_DIR,
    )
    try:
        detector.load()
        detector.open()
    except Exception:
        detector.close()
        logger.exception("检测器启动失败，暂不检测。请重新学习生成最新格式的正常特征")
        return None

    logger.info("检测器已启动")
    return detector


def stop_detector(detector):
    """关闭检测摄像头并结束检测器持有的常驻 BPU 进程。"""
    if detector is not None:
        detector.close()
        logger.info("检测器已关闭")


def run_detection_cycle(detector, local_url):
    """检测一帧画面；正常帧只记录日志，异常帧保存热力图并上报。"""
    if detector is None:
        return

    try:
        result = detector.detect_once()
        if result["skipped"]:
            logger.info(
                "当前画面没有有效布面，跳过异常检测: mode=%s",
                result["fabric_mode"],
            )
        elif result["is_anomaly"]:
            logger.warning(
                "PatchCore 检测到异常: score=%.6f threshold=%.6f valid_patches=%d",
                result["score"],
                result["threshold"],
                result["valid_patch_count"],
            )
            report_detection(
                DEFECT_NAME,
                local_url=local_url,
                image_path=result["image_path"],
                defects=result["defects"],
            )
        else:
            logger.info(
                "PatchCore 检测正常: score=%.6f threshold=%.6f valid_patches=%d",
                result["score"],
                result["threshold"],
                result["valid_patch_count"],
            )
    except Exception:
        logger.exception("检测失败")


def main():
    """启动服务和硬件监听，并持续处理检测、学习、停机和复机事件。"""
    setup_logging()
    local_url = local_url_from_config(LOCAL_CONFIG_PATH)

    learning_active = False

    # 正常样本采集器
    normal_recorder = NormalSampleRecorder(
        image_dir=NORMAL_IMAGES_DIR,
        target_count=60,
        sample_interval=0.5,  # 采样的间隔
        output_size=(320, 180),
    )
    event_queue = Queue()

    start_local_server_in_background(LOCAL_CONFIG_PATH, event_queue=event_queue)
    logger.info("检测结果将上报到本地端: %s", local_url)

    check_all_device(event_queue)
    detector = start_detector_if_ready()
    machine_stopped = False

    while True:
        try:
            event = event_queue.get(timeout=0.01)
        except Empty:
            if not learning_active and not machine_stopped:
                run_detection_cycle(detector, local_url)
            continue

        if event == "停机":
            if not machine_stopped:
                logger.warning("收到停机命令，停止检测并打开报警")
                stop_detector(detector)
                detector = None
                alarm_on()
                machine_stopped = True
            continue

        if event == "复机":
            alarm_off()
            if machine_stopped:
                logger.info("收到复机命令，关闭报警并恢复检测")
                detector = start_detector_if_ready()
                machine_stopped = False
            else:
                logger.info("收到复机命令，已关闭报警灯")
            continue

        if machine_stopped:
            logger.info("设备停机中，忽略事件: %s", event)
            continue

        if event == "学习请求":
            if learning_active:
                logger.warning("学习任务正在进行，忽略重复请求")
                continue

            # 学习采样要使用摄像头。进入学习流程前，先释放检测摄像头。
            stop_detector(detector)
            detector = None

            normal_recorder.prepare_learning()
            learning_active = True
            logger.info("收到学习请求，等待左限位开始保存: %s", NORMAL_IMAGES_DIR)

        elif event == "左限位":
            if learning_active and not normal_recorder.is_recording:
                logger.info("左限位触发，开始本趟正常样本保存")
                try:
                    normal_recorder.start_recording()
                except Exception:
                    logger.exception("正常样本保存启动失败")
                    learning_active = False
                    detector = start_detector_if_ready()

        elif event == "右限位":
            if normal_recorder.is_recording:
                normal_recorder.stop_recording()

                if normal_recorder.is_enough():
                    learning_active = False
                    logger.info("正常样本数量足够，开始建立 normal bank")
                    try:
                        build_normal_bank(NORMAL_IMAGES_DIR, MEMORY_BANK_PATH)
                    except Exception:
                        logger.exception("normal bank 建立失败，继续使用上一次学习结果")
                    detector = start_detector_if_ready()
                else:
                    logger.info(
                        "正常样本数量不足，等待下一次左限位继续保存: %d/%d",
                        normal_recorder.saved_count,
                        normal_recorder.target_count,
                    )


if __name__ == "__main__":
    main()
