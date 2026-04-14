"""
Servicio OCR con PaddleOCR.
Encapsula la inicialización del motor y la ejecución de OCR sobre imágenes.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
from paddleocr import PaddleOCR

from app.config import (
    OCR_LANG, OCR_USE_ANGLE_CLS, OCR_USE_GPU,
    OCR_DET_DB_THRESH, OCR_DET_DB_BOX_THRESH,
    OCR_DET_DB_UNCLIP_RATIO, OCR_DET_LIMIT_SIDE_LEN,
)
from app.services.preprocessing_service import preprocess_image
from app.utils.text_utils import reconstruir_texto_ocr, calcular_confianza_promedio

logger = logging.getLogger(__name__)

# Singleton del motor OCR para no reinicializar en cada request
_ocr_engine: Optional[PaddleOCR] = None


def _get_ocr_engine() -> PaddleOCR:
    """Inicializa y retorna el motor PaddleOCR (singleton)."""
    global _ocr_engine
    if _ocr_engine is None:
        logger.info(
            "Inicializando PaddleOCR (lang=%s, angle_cls=%s, gpu=%s)",
            OCR_LANG, OCR_USE_ANGLE_CLS, OCR_USE_GPU,
        )
        _ocr_engine = PaddleOCR(
            use_angle_cls=OCR_USE_ANGLE_CLS,
            lang=OCR_LANG,
            use_gpu=OCR_USE_GPU,
            show_log=False,
            det_model_dir="C:/paddleocr_models/det",
            rec_model_dir="C:/paddleocr_models/rec",
            cls_model_dir="C:/paddleocr_models/cls",
            # Parámetros de detección para documentos escaneados
            det_db_thresh=OCR_DET_DB_THRESH,
            det_db_box_thresh=OCR_DET_DB_BOX_THRESH,
            det_db_unclip_ratio=OCR_DET_DB_UNCLIP_RATIO,
            det_limit_side_len=OCR_DET_LIMIT_SIDE_LEN,
        )
        logger.info("PaddleOCR inicializado correctamente")
    return _ocr_engine


class OCRResult:
    """Encapsula el resultado de una ejecución de OCR."""

    def __init__(self, raw_result: list, texto_crudo: str, confianza: Optional[float]):
        self.raw_result = raw_result
        self.texto_crudo = texto_crudo
        self.confianza = confianza


def ejecutar_ocr(image_path: str, use_preprocessing: bool = True) -> OCRResult:
    """
    Ejecuta OCR sobre una imagen.

    Args:
        image_path: Ruta a la imagen.
        use_preprocessing: Si True, aplica preprocesamiento antes del OCR.

    Returns:
        OCRResult con texto reconstruido, resultado crudo y confianza.

    Raises:
        RuntimeError: Si el OCR falla.
    """
    engine = _get_ocr_engine()

    try:
        if use_preprocessing:
            logger.info("Preprocesando imagen antes de OCR: %s", image_path)
            img = preprocess_image(image_path)
        else:
            img = image_path

        logger.info("Ejecutando OCR sobre: %s", image_path)
        result = engine.ocr(img, cls=OCR_USE_ANGLE_CLS)

        if not result or not result[0]:
            logger.warning("OCR no detectó texto en la imagen")
            return OCRResult(raw_result=[], texto_crudo="", confianza=None)

        # PaddleOCR retorna lista de listas (una por página)
        page_result = result[0]

        texto = reconstruir_texto_ocr(page_result)
        confianza = calcular_confianza_promedio(page_result)

        logger.info(
            "OCR completado: %d detecciones, confianza=%.4f, largo_texto=%d",
            len(page_result),
            confianza or 0,
            len(texto),
        )

        return OCRResult(
            raw_result=page_result,
            texto_crudo=texto,
            confianza=confianza,
        )

    except Exception as e:
        logger.error("Error en OCR: %s", str(e), exc_info=True)
        raise RuntimeError(f"Fallo en el motor OCR: {str(e)}")
