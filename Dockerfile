FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY agrivision ./agrivision
COPY artifacts ./artifacts

EXPOSE 10000

CMD ["sh", "-c", "uvicorn agrivision.api.main:app --host 0.0.0.0 --port ${PORT:-10000}"]