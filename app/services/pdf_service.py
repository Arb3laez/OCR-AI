"""
Servicio para conversión de PDF a imágenes.
Usa pdf2image (que requiere poppler instalado).
"""

from __future__ import annotations

import os
import logging

from app.config import PDF_DPI, TEMP_FOLDER

logger = logging.getLogger(__name__)


def pdf_to_images(pdf_path: str, max_pages: int = 1) -> list[str]:
    """
    Convierte un PDF a imágenes (una por página).
    Retorna lista de rutas de las imágenes generadas.

    Args:
        pdf_path: Ruta al archivo PDF.
        max_pages: Número máximo de páginas a convertir (MVP = 1).

    Returns:
        Lista de rutas de imágenes temporales generadas.

    Raises:
        ImportError: Si pdf2image no está instalado.
        RuntimeError: Si la conversión falla.
    """
    try:
        from pdf2image import convert_from_path
    except ImportError:
        raise ImportError(
            "pdf2image no está instalado. "
            "Instálalo con: pip install pdf2image. "
            "También necesitas poppler: https://github.com/oschwartz10612/poppler-windows/releases"
        )

    os.makedirs(TEMP_FOLDER, exist_ok=True)

    try:
        logger.info("Convirtiendo PDF: %s (max_pages=%d, dpi=%d)", pdf_path, max_pages, PDF_DPI)

        poppler_path = r"C:\poppler\poppler-24.08.0\Library\bin"

        images = convert_from_path(
            pdf_path,
            dpi=PDF_DPI,
            first_page=1,
            last_page=max_pages,
            poppler_path=poppler_path,
        )

        image_paths = []
        base_name = os.path.splitext(os.path.basename(pdf_path))[0]

        for i, img in enumerate(images):
            img_path = os.path.join(TEMP_FOLDER, f"{base_name}_page_{i + 1}.png")
            img.save(img_path, "PNG")
            image_paths.append(img_path)
            logger.info("Página %d guardada: %s", i + 1, img_path)

        return image_paths

    except Exception as e:
        logger.error("Error convirtiendo PDF a imágenes: %s", str(e))
        raise RuntimeError(f"No se pudo convertir el PDF: {str(e)}")
