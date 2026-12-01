FROM python:3.12-slim

WORKDIR /app/backend

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY backend /app/backend
COPY frontend /app/frontend

ENV API_HOST=0.0.0.0
ENV API_PORT=5050
ENV FRONTEND_DIR=/app/frontend
ENV YOLO_MODELS_DIR=/app/backend/models

EXPOSE 5050

CMD ["python", "main.py"]
