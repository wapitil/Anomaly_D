FROM python:3.10-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

RUN pip install --no-cache-dir fastapi uvicorn

COPY main.py wechat_demo.py ./
COPY static ./static

EXPOSE 8000

CMD ["python", "main.py"]
