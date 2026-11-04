import logging
import sys
import time
from datetime import datetime
from pathlib import Path
from queue import Queue

# 板端入口：直接 python3 rdk/main.py 运行时，把仓库根加进 sys.path 以导入 core.vision
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hardware.device import alarm_off, alarm_on, check_all_device
from rdk_server.client import local_url_from_config, report_detection
from rdk_server.server import local_device_is_stopped, start_local_server_in_background
from core.vision.detect import DEFECT_NAME, VisionDetector
from core.vision.image_archive import save_anomaly_images, save_low_fabric_images
from core.vision.patchcore import build_normal_bank
from core.vision.train import CAPTURE_INTERVAL, NormalSampleRecorder

logger = logging.getLogger(__name__)
PROJECT_DIR = Path(__file__).resolve().parent
LOCAL_CONFIG_PATH = PROJECT_DIR / "rdk_server" / "local_config.json"
NORMAL_IMAGES_DIR = PROJECT_DIR / "data" / "normal_training_images"
LEARNING_IMAGES_DIR = PROJECT_DIR / "data" / "learning_inspection_images"
ANOMALY_ARCHIVE_DIR = PROJECT_DIR / "data" / "anomaly_images"
MEMORY_BANK_PATH = PROJECT_DIR / "models" / "current_memory_bank.npz"


def setup_logging():
    """设置主程序使用的日志格式。"""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def start_detector_if_ready():
    """正常特征库可用时启动检测器。"""
    if not MEMORY_BANK_PATH.exists():
        logger.warning("未找到正常特征，暂不启动检测: %s", MEMORY_BANK_PATH)
        return None

    detector = VisionDetector(
        memory_bank_path=MEMORY_BANK_PATH,
        anomaly_pending_dir=ANOMALY_ARCHIVE_DIR / "待确认",
    )
    detector.load()
    detector.open()

    logger.info("检测器已启动")
    return detector


def stop_detector(detector):
    """关闭检测摄像头并结束检测器持有的常驻 BPU 进程。"""
    if detector is not None:
        detector.close()
        logger.info("检测器已关闭")


def archive_current_bank():
    if not MEMORY_BANK_PATH.exists():
        return

    previous_path = MEMORY_BANK_PATH.with_name("previous_memory_bank.npz")
    MEMORY_BANK_PATH.replace(previous_path)
    logger.warning("旧 normal bank 已归档: %s", previous_path)


def run_detection_cycle(detector, local_url):
    """检测一帧画面；正常帧只记录日志，异常帧保存框选结果并上报。"""
    if detector is None:
        return {"status": "skipped"}

    result = detector.detect_once()
    if result["status"] == "skipped":
        # ! 测试保存功能，不需要时可直接注释下一行。
        save_low_fabric_images(result, ANOMALY_ARCHIVE_DIR)
        logger.info(
            "当前画面有效布面不足，跳过异常检测: mode=%s",
            result["fabric_mode"],
        )
    elif result["status"] == "anomaly":
        # 检测时间带上设备时区，总服务端可以直接还原正确的北京时间。
        result["detected_at"] = datetime.now().astimezone()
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
            detected_at=result["detected_at"].isoformat(timespec="seconds"),
        )
    else:
        logger.info(
            "PatchCore 检测正常: score=%.6f threshold=%.6f valid_patches=%d",
            result["score"],
            result["threshold"],
            result["valid_patch_count"],
        )
    return result


def main():
    """启动服务和硬件监听，并持续处理检测、学习、停机和复机事件。"""
    setup_logging()
    local_url = local_url_from_config(LOCAL_CONFIG_PATH)

    learning_active = False
    detection_trip_active = False
    detection_paused = False
    pending_anomaly = None
    next_learning_time = 0.0
    next_detection_time = 0.0

    # 正常样本采集器
    normal_recorder = NormalSampleRecorder(
        image_dir=NORMAL_IMAGES_DIR,
        inspection_dir=LEARNING_IMAGES_DIR,
        learning_trips=2,
        output_size=(320, 180),
    )
    event_queue = Queue()

    start_local_server_in_background(LOCAL_CONFIG_PATH, event_queue=event_queue)
    logger.info("检测结果将上报到本地端: %s", local_url)

    check_all_device(event_queue)
    machine_stopped = local_device_is_stopped()
    if machine_stopped:
        alarm_on()
        detector = None
        logger.warning("恢复本地停机状态，等待网页下发复机命令")
    else:
        detector = start_detector_if_ready()

    while True:
        if event_queue.empty():
            now = time.monotonic()
            if learning_active and normal_recorder.is_recording:
                if now >= next_learning_time:
                    normal_recorder.capture_once()

                    # 学习和正式检测都按相同的 0.5 秒总周期取图。
                    next_learning_time += CAPTURE_INTERVAL
                    if next_learning_time < time.monotonic():
                        next_learning_time = time.monotonic() + CAPTURE_INTERVAL
                else:
                    time.sleep(0.005)
                continue

            can_detect = (
                detection_trip_active
                and not detection_paused
                and not learning_active
                and not machine_stopped
            )
            if can_detect and now >= next_detection_time:
                result = run_detection_cycle(detector, local_url)

                # 第一次缺陷异常上报后暂停本趟，不再继续取图检测。
                if result["status"] == "anomaly":
                    pending_anomaly = result
                    detection_paused = True
                    logger.warning("本趟检测已暂停，等待停机或复机命令")

                # 保持每张画面的总周期为 0.5 秒。
                next_detection_time += CAPTURE_INTERVAL
                if next_detection_time < time.monotonic():
                    next_detection_time = time.monotonic() + CAPTURE_INTERVAL
            else:
                time.sleep(0.005)
            continue
        event = event_queue.get()

        if event == "停机":
            if pending_anomaly is not None:
                # 异常图片归档功能，不需要时可直接注释下一行。
                save_anomaly_images(pending_anomaly, ANOMALY_ARCHIVE_DIR, "停机")
                pending_anomaly = None
            if not machine_stopped:
                logger.warning("收到停机命令，停止检测并打开报警")
                if learning_active:
                    normal_recorder.close()
                    learning_active = False
                    logger.warning("当前学习已中止，需要重新发起学习")
                stop_detector(detector)
                detector = None
                alarm_on()
                machine_stopped = True
            continue

        if event == "复机":
            if pending_anomaly is not None:
                # 异常图片归档功能，不需要时可直接注释下一行。
                save_anomaly_images(pending_anomaly, ANOMALY_ARCHIVE_DIR, "误报")
                pending_anomaly = None
            alarm_off()
            if machine_stopped:
                logger.info("收到复机命令，关闭报警并恢复检测")
                detector = start_detector_if_ready()
                machine_stopped = False
                detection_paused = False
                next_detection_time = time.monotonic()
            else:
                logger.info("收到复机命令，已关闭报警灯")
                detection_paused = False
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
            detection_trip_active = False
            archive_current_bank()

            normal_recorder.prepare_learning()
            learning_active = True
            logger.info("收到学习请求，等待开始限位触发: %s", NORMAL_IMAGES_DIR)

        elif event == "开始限位":
            if learning_active and not normal_recorder.is_recording:
                logger.info("开始限位触发，开始本趟固定周期学习")
                normal_recorder.start_recording()
                next_learning_time = time.monotonic()
            elif detector is not None and not detection_paused:
                detection_trip_active = True
                next_detection_time = time.monotonic()
                logger.info("开始限位触发，开始本趟正式检测")

        elif event == "停止限位":
            if normal_recorder.is_recording:
                trip_completed = normal_recorder.finish_trip()
                if not trip_completed:
                    continue

                if normal_recorder.is_complete():
                    learning_active = False
                    normal_recorder.close()
                    logger.info("两趟学习完成，开始建立 normal bank")
                    build_normal_bank(
                        NORMAL_IMAGES_DIR,
                        MEMORY_BANK_PATH,
                        mask_dir=normal_recorder.mask_dir,
                        color_threshold=normal_recorder.color_threshold,
                        fabric_colors=normal_recorder.fabric_colors,
                    )
                    detector = start_detector_if_ready()
                else:
                    logger.info(
                        "第 %d/%d 趟学习完成，等待开始限位触发下一趟",
                        normal_recorder.completed_trips,
                        normal_recorder.learning_trips,
                    )
            elif detection_trip_active:
                detection_trip_active = False


if __name__ == "__main__":
    main()
