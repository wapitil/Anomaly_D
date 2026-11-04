USE [HH_QYGL_JD]
GO
/****** Object:  StoredProcedure [dbo].[OA_FSQQ11]    Script Date: 2026-1-30 17:11:07 ******/
SET ANSI_NULLS ON
GO
SET QUOTED_IDENTIFIER ON
GO


ALTER procedure [dbo].[OA_FSQQ11]	--发送请求
@userid   int,
@openid   varchar(500),
@url   varchar(500),  --超链接
@templateNumber   varchar(500),		--推送消息模板ID
@msgHead   varchar(500)	,	--消息标题
@msgFoot   varchar(500)	,	--消息备注
@msg1   varchar(500)	,	--消息第一栏内容
@msg2   varchar(500)	,	--消息第二栏内容
@msg3   varchar(500)	,	--消息第三栏内容
@msg4   varchar(500)	,	--消息第四栏内容
@msg5   varchar(500),		--消息第五栏内容
@msg6   varchar(500),		--消息第六栏内容
@color1  varchar(500),		--消息第一栏内容字体颜色
@color2  varchar(500),		--消息第二栏内容字体颜色
@color3  varchar(500),		--消息第三栏内容字体颜色
@color4  varchar(500),		--消息第四栏内容字体颜色
@color5  varchar(500),		--消息第五栏内容字体颜色
@color6  varchar(500),		--消息第六栏内容字体颜色
@h_color  varchar(500),		--消息标题内容字体颜色
@f_color  varchar(500),		--消息备注内容字体颜色
@ResponseText varchar(8000)  OUTPUT

as
--第一次使用时必须开启请求配置
--begin
--sp_configure 'show advanced options', 1;
--GO
--RECONFIGURE;
--GO
--sp_configure 'Ole Automation Procedures', 1;
--GO
--RECONFIGURE;
--GO
--end

declare @ServiceUrl as varchar(1000)
DECLARE @data varchar(max);		--加密内容
Declare @Object as Int
declare @returnText varchar(8000)
declare @errSrc  varchar(8000)
Declare @mydate as varchar(8000)		--请求内容
Declare @mm AS  varchar(500)		--密码
Declare @str AS  varchar(500)		--时间戳
Declare @hash AS  varchar(max)		--哈希加密值
Declare @xtrq AS  smalldatetime		--系统日期




set @xtrq=getdate()		--赋值当前系统时间

set @str= CONVERT(varchar(255), NEWID())		--赋值时间戳值

set @data=''   --加密内容制空

set @ServiceUrl = 'https://hhoa.hhzzzz.com/oa/api/other/other_send_template_msg' --restful api 接口

begin
set @mydate =  + '[' +
            '{"userid":"' + cast(@userid as varchar(max))
            + '","openid_g":"' + cast(@openid as varchar(max))
            + '","templateNumber":"' + cast(@templateNumber as varchar(max))
             + '","url":"' + cast(@url as varchar(max))
             + '","type":"' + cast('' as varchar(max))
             + '","msgHead":"' + cast(@msgHead as varchar(max))
             + '","send_time":"' + cast(0 as varchar(max))
             + '","msgFoot":"' + cast(@msgFoot as varchar(max))
             + '","msg1":"' + cast(@msg1 as varchar(max))
             + '","msg2":"' + cast(@msg2 as varchar(max))
             + '","msg3":"' + cast(@msg3 as varchar(max))
             + '","msg4":"' + cast(@msg4 as varchar(max))
              + '","msg5":"' + cast(@msg5 as varchar(max))
              + '","msg6":"' + cast(@msg6 as varchar(max))
              + '","h_color":"' + cast(@h_color as varchar(max))
              + '","f_color":"' + cast(@f_color as varchar(max))
                + '","color1":"' + cast(@color1 as varchar(max))
                + '","color2":"' + cast(@color2 as varchar(max))
                + '","color3":"' + cast(@color3 as varchar(max))
                + '","color4":"' + cast(@color4 as varchar(max))
                + '","color5":"' + cast(@color5 as varchar(max))
                + '","color6":"' + cast(@color6 as varchar(max))
            +'"}'
 + ']'
end

set @hash='059_EBDD5-Bc94D#383%1Af2&455.e8C401@E84B'+CAST(DATEDIFF(S,'1970-01-01 08:00:00', @xtrq) AS VARCHAR(max))+@str
select @hash as hash

set @mm=substring(sys.fn_sqlvarbasetostr(HashBytes('MD5',@hash)),3,32)
select @mm AS mm
set @data='{"data":'+@mydate+',"strRandom":"'+@str+'","numRandom":'+'"'+CAST(DATEDIFF(S,'1970-01-01 08:00:00', @xtrq) AS VARCHAR(max))+'"'+',"hash":'+'"'+@mm+'"'+'}'

--set @data='{"data":"123"}'
select @data as data
Exec sp_OACreate 'Msxml2.ServerXMLHTTP.3.0', @Object OUT;
Exec sp_OAMethod @Object, 'open', NULL, 'POST',@ServiceUrl,'false'

select @Object as Object
EXEC SP_OAMethod @object,'setRequestHeader',null,'Content-Type','application/json'

Exec sp_OAMethod @Object, 'send', null, @data --发送数据
Exec sp_OAMethod @Object, 'responseText', @ResponseText OUTPUT
EXEC sp_OAGetErrorInfo @Object, @returnText OUTPUT --异常输出
Select  @ResponseText as  Response,@Object as  Request,@returnText as returnText

Exec sp_OADestroy @Object
