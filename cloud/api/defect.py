from fastapi import APIRouter, Request, HTTPException
from pydantic import BaseModel
from typing import Optional
from datetime import datetime, timedelta
from services.image import get_image_service
from services.logger import get_logger
from services.queue import get_queue
from services.database import get_database_service
from websocket.manager import get_manager
from middleware.auth import validate_camera_token
from config import Config

# 中国时区 (UTC+8)
CHINA_TZ = timedelta(hours=8)

router = APIRouter(prefix="/api", tags=["defect"])

image_service = get_image_service()
logger = get_logger()
queue = get_queue()
manager = get_manager()
db_service = get_database_service()

class DefectReport(BaseModel):
    deviceID: str
    imageBase64: str
    defectName: str
    timestamp: Optional[str] = None
    severity: Optional[str] = "medium"

@router.post("/defect")
async def report_defect(report: DefectReport, request: Request):
    """接收摄像头瑕疵上报"""
    # 验证 Token
    validate_camera_token(request)

    # 保存图像
    try:
        image_url = image_service.save_base64_image(report.deviceID, report.imageBase64)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    # 构造消息
    message = {
        "imageUrl": image_url,
        "defectName": report.defectName,
        "timestamp": report.timestamp,
        "severity": report.severity
    }

    # 记录日志
    logger.log_defect(report.deviceID, report.defectName, report.severity, image_url)

    # 存储到数据库
    try:
        # 转换时间戳格式为 MySQL DATETIME 格式
        db_timestamp = report.timestamp
        if db_timestamp:
            # ISO 8601 格式转 MySQL DATETIME 格式
            # 2026-01-28T06:30:43.538229Z -> 2026-01-28 06:30:43
            db_timestamp = db_timestamp.replace('T', ' ').replace('Z', '').split('.')[0]
        else:
            # 使用中国时区的当前时间
            db_timestamp = (datetime.utcnow() + CHINA_TZ).strftime("%Y-%m-%d %H:%M:%S")

        db_service.insert_defect_record(
            device_id=report.deviceID,
            defect_name=report.defectName,
            severity=report.severity,
            image_url=image_url,
            timestamp=db_timestamp
        )
    except Exception as e:
        # 数据库存储失败不影响主流程
        pass

    # 发送到设备
    queued = False
    if manager.is_connected(report.deviceID):
        await manager.send_to_device(report.deviceID, {"type": "defect", "data": message})
    else:
        # 设备离线，加入队列
        queue.add(report.deviceID, message)
        queued = True

    return {
        "code": 0,
        "message": "queued" if queued else "success",
        "data": {
            "imageUrl": image_url,
            "queued": queued
        }
    }

@router.get("/defects/history")
async def get_history(
    deviceID: Optional[str] = None,
    startTime: Optional[str] = None,
    endTime: Optional[str] = None,
    isDefect: Optional[int] = None,
    page: int = 1,
    pageSize: int = 20
):
    """查询历史瑕疵记录"""
    try:
        result = db_service.query_records(
            device_id=deviceID,
            start_time=startTime,
            end_time=endTime,
            is_defect=isDefect,
            page=page,
            page_size=pageSize
        )
        return {
            "code": 0,
            "message": "success",
            "data": result
        }
    except Exception as e:
        return {
            "code": 1,
            "message": f"Database error: {str(e)}",
            "data": {
                "total": 0,
                "page": page,
                "pageSize": pageSize,
                "records": []
            }
        }

@router.get("/defects/statistics")
async def get_statistics(
    deviceID: Optional[str] = None,
    startTime: Optional[str] = None,
    endTime: Optional[str] = None,
    groupBy: str = "hour"
):
    """查询瑕疵统计数据
    groupBy: hour(按小时), day(按天), device(按设备), defect(按异常类型), severity(按严重程度)
    """
    try:
        result = db_service.query_statistics(
            group_by=groupBy,
            device_id=deviceID,
            start_time=startTime,
            end_time=endTime
        )
        return {
            "code": 0,
            "message": "success",
            "data": result
        }
    except Exception as e:
        return {
            "code": 1,
            "message": f"Database error: {str(e)}",
            "data": {
                "groupBy": groupBy,
                "total": 0,
                "items": []
            }
        }


# ============ 人工审核相关API ============

class ReviewSubmit(BaseModel):
    """审核提交数据"""
    isDefect: int  # 1-是异常, 0-不是异常
    defectCategory: Optional[str] = None  # 异常类别
    reviewer: Optional[str] = None  # 审核人
    remark: Optional[str] = None  # 备注


@router.get("/review/pending")
async def get_pending_review(limit: int = 50):
    """获取待审核的记录列表"""
    try:
        records = db_service.get_pending_records(limit)
        return {
            "code": 0,
            "message": "success",
            "data": {
                "total": len(records),
                "records": records
            }
        }
    except Exception as e:
        return {
            "code": 1,
            "message": f"Database error: {str(e)}",
            "data": {"total": 0, "records": []}
        }


@router.get("/review/record/{record_id}")
async def get_review_record(record_id: int):
    """获取单条待审核记录的详情"""
    try:
        record = db_service.get_defect_record(record_id)
        if not record:
            return {
                "code": 1,
                "message": "Record not found",
                "data": None
            }
        return {
            "code": 0,
            "message": "success",
            "data": record
        }
    except Exception as e:
        return {
            "code": 1,
            "message": f"Database error: {str(e)}",
            "data": None
        }


@router.post("/review/submit/{record_id}")
async def submit_review(record_id: int, review: ReviewSubmit):
    """提交审核结果"""
    try:
        success = db_service.update_review_result(
            record_id=record_id,
            is_defect=review.isDefect,
            defect_category=review.defectCategory,
            reviewer=review.reviewer,
            remark=review.remark
        )
        if success:
            return {
                "code": 0,
                "message": "Review submitted successfully",
                "data": {"recordId": record_id}
            }
        else:
            return {
                "code": 1,
                "message": "Record not found or update failed",
                "data": None
            }
    except Exception as e:
        return {
            "code": 1,
            "message": f"Database error: {str(e)}",
            "data": None
        }
