"""
微信模板消息推送接口
转换自SQL Server存储过程 OA_FSQQ11
"""
import hashlib
import time
import uuid
import json
from datetime import datetime
from typing import Optional
import requests


class WeChatTemplateSender:
    """微信模板消息发送器"""

    # 固定密钥（与SQL存储过程一致）
    SECRET_KEY = "059_EBDD5-Bc94D#383%1Af2&455.e8C401@E84B"

    # API接口地址
    API_URL = "https://hhoa.hhzzzz.com/oa/api/other/other_send_template_msg"

    def __init__(self, api_url: Optional[str] = None):
        """
        初始化发送器

        Args:
            api_url: 自定义API地址，默认使用内置地址
        """
        if api_url:
            self.API_URL = api_url

    def _generate_hash(self, timestamp: int, str_random: str) -> str:
        """
        生成MD5哈希值

        Args:
            timestamp: Unix时间戳（秒）
            str_random: 随机字符串

        Returns:
            MD5加密后的32位字符串
        """
        hash_source = self.SECRET_KEY + str(timestamp) + str_random
        return hashlib.md5(hash_source.encode('utf-8')).hexdigest()

    def send_template_message(
        self,
        userid: int,
        openid: str,
        url: str,
        template_number: str,
        msg_head: str,
        msg_foot: str,
        msg1: str = "",
        msg2: str = "",
        msg3: str = "",
        msg4: str = "",
        msg5: str = "",
        msg6: str = "",
        color1: str = "",
        color2: str = "",
        color3: str = "",
        color4: str = "",
        color5: str = "",
        color6: str = "",
        h_color: str = "",
        f_color: str = "",
    ) -> dict:
        """
        发送微信模板消息

        Args:
            userid: 用户ID
            openid: 微信用户openid
            url: 点击消息后的跳转链接
            template_number: 微信模板消息ID
            msg_head: 消息标题
            msg_foot: 消息备注
            msg1-6: 消息内容（最多6条）
            color1-6: 对应消息内容的字体颜色
            h_color: 标题字体颜色
            f_color: 备注字体颜色

        Returns:
            dict: 包含响应状态和数据的字典
            {
                'success': bool,
                'response_text': str,
                'error': str (如果有错误)
            }
        """
        try:
            # 生成随机字符串和时间戳
            str_random = str(uuid.uuid4())
            timestamp = int(time.time())

            # 计算Unix时间戳（从1970-01-01 08:00:00开始，即北京时间）
            # SQL中使用的是DATEDIFF(S,'1970-01-01 08:00:00', @xtrq)
            # Python的time.time()返回的是从1970-01-01 00:00:00 UTC开始的秒数
            # 所以需要调整时区差异（北京时间是UTC+8，即8小时 = 28800秒）
            beijing_timestamp = timestamp

            # 构造数据
            data_item = {
                "userid": str(userid),
                "openid_g": openid,
                "templateNumber": template_number,
                "url": url,
                "type": "",
                "msgHead": msg_head,
                "send_time": "0",
                "msgFoot": msg_foot,
                "msg1": msg1,
                "msg2": msg2,
                "msg3": msg3,
                "msg4": msg4,
                "msg5": msg5,
                "msg6": msg6,
                "h_color": h_color,
                "f_color": f_color,
                "color1": color1,
                "color2": color2,
                "color3": color3,
                "color4": color4,
                "color5": color5,
                "color6": color6,
            }

            # 生成哈希
            hash_value = self._generate_hash(beijing_timestamp, str_random)

            # 构造请求数据
            payload = {
                "data": [data_item],
                "strRandom": str_random,
                "numRandom": str(beijing_timestamp),
                "hash": hash_value
            }

            # 发送HTTP POST请求
            headers = {
                "Content-Type": "application/json"
            }

            response = requests.post(
                self.API_URL,
                json=payload,
                headers=headers,
                timeout=30
            )

            return {
                "success": response.status_code == 200,
                "status_code": response.status_code,
                "response_text": response.text,
                "response_json": response.json() if response.headers.get('content-type', '').startswith('application/json') else None,
            }

        except requests.exceptions.RequestException as e:
            return {
                "success": False,
                "error": f"请求异常: {str(e)}"
            }
        except Exception as e:
            return {
                "success": False,
                "error": f"未知错误: {str(e)}"
            }


# 便捷函数
def send_wechat_template(
    userid: int,
    openid: str,
    url: str,
    template_number: str,
    msg_head: str,
    msg_foot: str,
    **kwargs
) -> dict:
    """
    发送微信模板消息的便捷函数

    Args:
        userid: 用户ID
        openid: 微信用户openid
        url: 点击消息后的跳转链接
        template_number: 微信模板消息ID
        msg_head: 消息标题
        msg_foot: 消息备注
        **kwargs: 其他可选参数（msg1-6, color1-6, h_color, f_color等）

    Returns:
        dict: 响应结果
    """
    sender = WeChatTemplateSender()
    return sender.send_template_message(
        userid=userid,
        openid=openid,
        url=url,
        template_number=template_number,
        msg_head=msg_head,
        msg_foot=msg_foot,
        **kwargs
    )


# 使用示例
if __name__ == "__main__":
    # 示例：发送一条模板消息
    result = send_wechat_template(
        userid=1179,
        openid="o9JJH0tAMmcSp2yk8elC-D8yA8x0",
        # userid=12,
        # openid="o9JJH0ljAGOImGVL1CnBuikAfzdw",
        url="pages/index/index",
        template_number="chw-B-a3OrSJ980FZxXlrvwCEUxCuBUWLWRp4zqKnkk",
        msg_head="审批通知",
        msg_foot="请及时处理",
        msg1="周景鑫测试",
        msg2="测试微信公众号推送",
        msg3="申请人：张三",
        msg4="申请时间：2026-02-02",
        color1="#173177",
        h_color="#173177"
    )

    print("发送结果:")
    print(f"成功: {result.get('success')}")
    print(f"响应: {result.get('response_text')}")
    if result.get('error'):
        print(f"错误: {result.get('error')}")
