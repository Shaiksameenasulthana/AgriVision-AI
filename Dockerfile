FROM python:3.11-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY agrivision ./agrivision
COPY artifacts ./artifacts
COPY .env.example ./.env.example
EXPOSE 8000
CMD ["uvicorn", "agrivision.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
