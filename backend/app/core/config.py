"""Core configuration for Vietnamese Traffic Sign Recognition Backend API."""

from __future__ import annotations

import os
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = BACKEND_ROOT.parent
FRONTEND_DIR = Path(os.getenv("FRONTEND_DIR", str(PROJECT_ROOT / "frontend")))
MODELS_DIR = Path(os.getenv("YOLO_MODELS_DIR", str(BACKEND_ROOT / "models")))

API_HOST = os.getenv("API_HOST", "127.0.0.1")
API_PORT = int(os.getenv("API_PORT", "5050"))
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "120"))
CORS_ORIGINS = os.getenv("CORS_ORIGINS", "*")
