import pymysql
from pathlib import Path
from typing import Optional, List, Dict, Any
from contextlib import contextmanager
from datetime import datetime
from config import Config


class DatabaseService:
    def __init__(self):
        self.config = {
            'host': Config.MYSQL_HOST,
            'port': Config.MYSQL_PORT,
            'user': Config.MYSQL_USER,
            'password': Config.MYSQL_PASSWORD,
            'database': Config.MYSQL_DATABASE,
            'charset': Config.MYSQL_CHARSET,
            'cursorclass': pymysql.cursors.DictCursor
        }

    @contextmanager
    def get_connection(self):
        """获取数据库连接的上下文管理器"""
        conn = pymysql.connect(**self.config)
        try:
            yield conn
        finally:
            conn.close()

    def init_database(self):
        """初始化数据库和表"""
        # 先连接到MySQL服务器（不指定数据库）
        config_without_db = self.config.copy()
        config_without_db.pop('database', None)

        conn = pymysql.connect(**config_without_db)
        try:
            cursor = conn.cursor()
            # 创建数据库
            cursor.execute(f"CREATE DATABASE IF NOT EXISTS {Config.MYSQL_DATABASE} CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci")
            conn.commit()
        finally:
            conn.close()

        # 连接到指定数据库并创建表
        with self.get_connection() as conn:
            cursor = conn.cursor()

            # 创建缺陷记录表
            create_table_sql = """
            CREATE TABLE IF NOT EXISTS defect_records (
                id BIGINT AUTO_INCREMENT PRIMARY KEY,
                device_id VARCHAR(100) NOT NULL,
                defect_name VARCHAR(200) NOT NULL,
                severity VARCHAR(50) DEFAULT 'medium',
                image_url VARCHAR(500) NOT NULL,
                timestamp DATETIME NOT NULL,
                is_defect TINYINT(1) DEFAULT NULL COMMENT 'NULL-未审核, 1-是异常, 0-不是异常',
                defect_category VARCHAR(200) DEFAULT NULL COMMENT '人工审核的异常类别',
                reviewer VARCHAR(100) DEFAULT NULL COMMENT '审核人',
                review_time DATETIME DEFAULT NULL COMMENT '审核时间',
                remark TEXT DEFAULT NULL COMMENT '备注',
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                updated_at DATETIME DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
                INDEX idx_device_id (device_id),
                INDEX idx_timestamp (timestamp),
                INDEX idx_is_defect (is_defect),
                INDEX idx_review_time (review_time)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
            """
            cursor.execute(create_table_sql)
            conn.commit()

    def insert_defect_record(self, device_id: str, defect_name: str, severity: str,
                             image_url: str, timestamp: str) -> int:
        """插入缺陷记录"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            sql = """
            INSERT INTO defect_records (device_id, defect_name, severity, image_url, timestamp)
            VALUES (%s, %s, %s, %s, %s)
            """
            cursor.execute(sql, (device_id, defect_name, severity, image_url, timestamp))
            conn.commit()
            return cursor.lastrowid

    def get_defect_record(self, record_id: int) -> Optional[Dict[str, Any]]:
        """获取单条缺陷记录"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            sql = "SELECT * FROM defect_records WHERE id = %s"
            cursor.execute(sql, (record_id,))
            record = cursor.fetchone()
            # 转换字段名为驼峰命名
            return self._convert_record_to_camel_case(record)

    def get_pending_records(self, limit: int = 50) -> List[Dict[str, Any]]:
        """获取待审核的记录"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            sql = """
            SELECT * FROM defect_records
            WHERE is_defect IS NULL
            ORDER BY timestamp DESC
            LIMIT %s
            """
            cursor.execute(sql, (limit,))
            records = cursor.fetchall()
            # 转换字段名为驼峰命名
            return [self._convert_record_to_camel_case(r) for r in records]

    def update_review_result(self, record_id: int, is_defect: int,
                             defect_category: Optional[str] = None,
                             reviewer: Optional[str] = None,
                             remark: Optional[str] = None) -> bool:
        """更新审核结果"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            sql = """
            UPDATE defect_records
            SET is_defect = %s,
                defect_category = %s,
                reviewer = %s,
                review_time = NOW(),
                remark = %s
            WHERE id = %s
            """
            cursor.execute(sql, (is_defect, defect_category, reviewer, remark, record_id))
            conn.commit()
            return cursor.rowcount > 0

    def _convert_record_to_camel_case(self, record: Dict[str, Any]) -> Dict[str, Any]:
        """将数据库记录的字段名转换为驼峰命名"""
        if not record:
            return record

        field_map = {
            'device_id': 'deviceID',
            'defect_name': 'defectName',
            'image_url': 'imageUrl',
            'is_defect': 'isDefect',
            'defect_category': 'defectCategory',
            'review_time': 'reviewTime',
            'created_at': 'createdAt',
            'updated_at': 'updatedAt'
        }

        converted = {}
        for key, value in record.items():
            new_key = field_map.get(key, key)
            converted[new_key] = value

        return converted

    def query_records(self, device_id: Optional[str] = None,
                      start_time: Optional[str] = None,
                      end_time: Optional[str] = None,
                      is_defect: Optional[int] = None,
                      page: int = 1,
                      page_size: int = 20) -> Dict[str, Any]:
        """查询缺陷记录"""
        with self.get_connection() as conn:
            cursor = conn.cursor()

            # 构建查询条件
            conditions = []
            params = []

            if device_id:
                conditions.append("device_id = %s")
                params.append(device_id)
            if start_time:
                conditions.append("timestamp >= %s")
                params.append(start_time)
            if end_time:
                conditions.append("timestamp <= %s")
                params.append(end_time)
            if is_defect is not None:
                conditions.append("is_defect = %s")
                params.append(is_defect)

            where_clause = " AND ".join(conditions) if conditions else "1=1"

            # 查询总数
            count_sql = f"SELECT COUNT(*) as total FROM defect_records WHERE {where_clause}"
            cursor.execute(count_sql, params)
            total = cursor.fetchone()['total']

            # 查询记录
            offset = (page - 1) * page_size
            query_sql = f"""
            SELECT * FROM defect_records
            WHERE {where_clause}
            ORDER BY timestamp DESC
            LIMIT %s OFFSET %s
            """
            cursor.execute(query_sql, params + [page_size, offset])
            records = cursor.fetchall()

            # 转换字段名为驼峰命名
            converted_records = [self._convert_record_to_camel_case(r) for r in records]

            return {
                'total': total,
                'page': page,
                'page_size': page_size,
                'records': converted_records
            }

    def query_statistics(self, group_by: str,
                        device_id: Optional[str] = None,
                        start_time: Optional[str] = None,
                        end_time: Optional[str] = None) -> Dict[str, Any]:
        """查询统计数据

        Args:
            group_by: 分组方式 (hour/day/device/defect/severity)
            device_id: 设备ID过滤
            start_time: 开始时间
            end_time: 结束时间

        Returns:
            包含统计数据的字典
        """
        with self.get_connection() as conn:
            cursor = conn.cursor()

            # 构建查询条件
            conditions = []
            params = []

            if device_id:
                conditions.append("device_id = %s")
                params.append(device_id)
            if start_time:
                conditions.append("timestamp >= %s")
                params.append(start_time)
            if end_time:
                conditions.append("timestamp <= %s")
                params.append(end_time)

            where_clause = " AND ".join(conditions) if conditions else "1=1"

            # 根据分组方式构建SQL
            if group_by == "hour":
                # 按小时分组: DATE_FORMAT(timestamp, '%Y-%m-%d %H:00:00')
                select_expr = "DATE_FORMAT(timestamp, '%Y-%m-%d %H:00:00') AS label"
            elif group_by == "day":
                # 按天分组: DATE_FORMAT(timestamp, '%Y-%m-%d')
                select_expr = "DATE_FORMAT(timestamp, '%Y-%m-%d') AS label"
            elif group_by == "device":
                select_expr = "device_id AS label"
            elif group_by == "defect":
                select_expr = "defect_name AS label"
            elif group_by == "severity":
                select_expr = "severity AS label"
            else:
                select_expr = "'全部' AS label"

            # 查询总数
            count_sql = f"SELECT COUNT(*) as total FROM defect_records WHERE {where_clause}"
            cursor.execute(count_sql, params)
            total = cursor.fetchone()['total']

            # 统计查询
            stats_sql = f"""
            SELECT {select_expr}, COUNT(*) AS count
            FROM defect_records
            WHERE {where_clause}
            GROUP BY label
            """
            cursor.execute(stats_sql, params)
            items = cursor.fetchall()

            # 按时间排序或按数量排序
            if group_by in ["hour", "day"]:
                items.sort(key=lambda x: x['label'])
            else:
                items.sort(key=lambda x: x['count'], reverse=True)

            return {
                'groupBy': group_by,
                'total': total,
                'items': items
            }


# 单例
_database_service_instance = None


def get_database_service():
    global _database_service_instance
    if _database_service_instance is None:
        _database_service_instance = DatabaseService()
        # 初始化数据库和表
        _database_service_instance.init_database()
    return _database_service_instance
