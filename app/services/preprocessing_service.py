"""
Servicio de preprocesamiento de imagen con OpenCV.
Mejora la calidad de la imagen antes de enviarla al OCR.
"""

import logging
from typing import Optional

import cv2
import numpy as np

from app.config import PREPROCESS_ENABLED

logger = logging.getLogger(__name__)


def preprocess_image(image_path: str) -> np.ndarray:
    """
    Lee una imagen y aplica preprocesamiento para mejorar resultados OCR.
    Retorna la imagen procesada como ndarray.

    Pipeline:
    1. Lectura de imagen
    2. Conversión a escala de grises
    3. Aumento de contraste (CLAHE)
    4. Eliminación de ruido
    5. Binarización adaptativa
    """
    img = cv2.imread(image_path)

    if img is None:
        raise ValueError(f"No se pudo leer la imagen: {image_path}")

    if not PREPROCESS_ENABLED:
        logger.info("Preprocesamiento desactivado, retornando imagen original")
        return img

    logger.info("Aplicando preprocesamiento a: %s", image_path)

    processed = _to_grayscale(img)
    processed = _enhance_contrast(processed)
    processed = _denoise(processed)
    # No binarizar: la binarización agresiva destruye texto en documentos CamScanner

    # Convertir de vuelta a 3 canales (PaddleOCR espera BGR o RGB)
    processed = cv2.cvtColor(processed, cv2.COLOR_GRAY2BGR)

    logger.info("Preprocesamiento completado")
    return processed


def _to_grayscale(img: np.ndarray) -> np.ndarray:
    """Convierte a escala de grises si la imagen es a color."""
    if len(img.shape) == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def _enhance_contrast(img: np.ndarray) -> np.ndarray:
    """
    Aplica CLAHE (Contrast Limited Adaptive Histogram Equalization).
    Mejora el contraste local, útil para documentos con iluminación desigual.
    """
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(img)


def _denoise(img: np.ndarray) -> np.ndarray:
    """
    Eliminación de ruido con filtro bilateral.
    Preserva bordes mientras suaviza ruido.
    """
    return cv2.bilateralFilter(img, d=9, sigmaColor=75, sigmaSpace=75)


def _binarize(img: np.ndarray) -> np.ndarray:
    """
    Binarización adaptativa gaussiana.
    Convierte la imagen a blanco y negro puro, mejorando la lectura del texto.
    """
    return cv2.adaptiveThreshold(
        img,
        maxValue=255,
        adaptiveMethod=cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        thresholdType=cv2.THRESH_BINARY,
        blockSize=11,
        C=2,
    )


def correct_orientation(img: np.ndarray) -> np.ndarray:
    """
    Corrección básica de orientación usando análisis de ángulo.
    NOTA: Esta es una implementación básica. Para producción,
    considerar usar tesseract OSD o modelos dedicados de orientación.
    """
    # Detectar bordes
    gray = _to_grayscale(img) if len(img.shape) == 3 else img
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)

    # Detectar líneas con Hough
    lines = cv2.HoughLinesP(
        edges, rho=1, theta=np.pi / 180,
        threshold=100, minLineLength=100, maxLineGap=10
    )

    if lines is None:
        return img

    # Calcular ángulo promedio de las líneas detectadas
    angles = []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        if abs(angle) < 45:  # Solo considerar líneas casi horizontales
            angles.append(angle)

    if not angles:
        return img

    median_angle = np.median(angles)

    # Solo corregir si el ángulo es significativo pero no excesivo
    if abs(median_angle) < 0.5 or abs(median_angle) > 10:
        return img

    logger.info("Corrigiendo orientación: %.2f grados", median_angle)

    h, w = img.shape[:2]
    center = (w // 2, h // 2)
    matrix = cv2.getRotationMatrix2D(center, median_angle, 1.0)
    rotated = cv2.warpAffine(
        img, matrix, (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )

    return rotated
