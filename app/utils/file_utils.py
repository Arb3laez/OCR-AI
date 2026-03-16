"""
Utilidades para manejo de archivos: validación, nombre seguro, limpieza.
"""

import os
import uuid
import logging
from pathlib import Path

from werkzeug.utils import secure_filename

from app.config import ALLOWED_EXTENSIONS, UPLOAD_FOLDER, TEMP_FOLDER

logger = logging.getLogger(__name__)


def allowed_file(filename: str) -> bool:
    """Verifica si la extensión del archivo está en la lista permitida."""
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def get_extension(filename: str) -> str:
    """Retorna la extensión del archivo en minúsculas."""
    return filename.rsplit(".", 1)[1].lower() if "." in filename else ""


def save_upload(file_storage) -> tuple[str, str]:
    """
    Guarda un archivo subido con nombre seguro y único.
    Retorna (ruta_completa, extensión).
    """
    original = secure_filename(file_storage.filename)
    ext = get_extension(original)
    unique_name = f"{uuid.uuid4().hex}.{ext}"
    filepath = os.path.join(UPLOAD_FOLDER, unique_name)

    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    file_storage.save(filepath)
    logger.info("Archivo guardado: %s", filepath)

    return filepath, ext


def cleanup_file(filepath: str) -> None:
    """Elimina un archivo temporal si existe."""
    try:
        if filepath and os.path.exists(filepath):
            os.remove(filepath)
            logger.info("Archivo limpiado: %s", filepath)
    except OSError as e:
        logger.warning("No se pudo eliminar %s: %s", filepath, e)


def cleanup_files(filepaths: list[str]) -> None:
    """Elimina una lista de archivos temporales."""
    for fp in filepaths:
        cleanup_file(fp)
