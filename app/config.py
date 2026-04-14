"""
Configuración central del proyecto.
Carga variables desde .env y define constantes del sistema.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Directorio base del proyecto
BASE_DIR = Path(__file__).resolve().parent.parent

# Directorios de trabajo
UPLOAD_FOLDER = os.getenv("UPLOAD_FOLDER", str(BASE_DIR / "uploads"))
TEMP_FOLDER = os.getenv("TEMP_FOLDER", str(BASE_DIR / "temp"))

# Extensiones permitidas para archivos subidos
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "pdf"}

# Tamaño máximo de archivo (16 MB por defecto)
MAX_CONTENT_LENGTH = int(os.getenv("MAX_CONTENT_LENGTH", 16 * 1024 * 1024))

# PaddleOCR
OCR_LANG = os.getenv("OCR_LANG", "es")
OCR_USE_ANGLE_CLS = os.getenv("OCR_USE_ANGLE_CLS", "true").lower() == "true"
OCR_USE_GPU = os.getenv("OCR_USE_GPU", "false").lower() == "true"

# PaddleOCR — Parámetros de detección (tuning para documentos escaneados)
OCR_DET_DB_THRESH = float(os.getenv("OCR_DET_DB_THRESH", 0.2))
OCR_DET_DB_BOX_THRESH = float(os.getenv("OCR_DET_DB_BOX_THRESH", 0.4))
OCR_DET_DB_UNCLIP_RATIO = float(os.getenv("OCR_DET_DB_UNCLIP_RATIO", 2.0))
OCR_DET_LIMIT_SIDE_LEN = int(os.getenv("OCR_DET_LIMIT_SIDE_LEN", 1920))

# Preprocesamiento
PREPROCESS_ENABLED = os.getenv("PREPROCESS_ENABLED", "true").lower() == "true"

# PDF
PDF_DPI = int(os.getenv("PDF_DPI", 300))

# Flask
FLASK_HOST = os.getenv("FLASK_HOST", "0.0.0.0")
FLASK_PORT = int(os.getenv("FLASK_PORT", 5000))
FLASK_DEBUG = os.getenv("FLASK_DEBUG", "true").lower() == "true"

# Limpieza automática de archivos temporales
AUTO_CLEANUP = os.getenv("AUTO_CLEANUP", "true").lower() == "true"


# OpenAI GPT-4o Vision
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
AI_EXTRACTION_ENABLED = os.getenv("AI_EXTRACTION_ENABLED", "false").lower() == "true"
