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


def corregir_rotacion_si_necesario(image_path: str) -> str:
    """
    Lee la imagen, detecta si está rotada 90° y si es así,
    guarda la imagen corregida sobreescribiendo el archivo original.
    Retorna la misma ruta.
    """
    img = cv2.imread(image_path)
    if img is None:
        return image_path

    corrected = _detect_and_fix_rotation_90(img)
    if corrected is not img:  # Solo guardar si se rotó
        cv2.imwrite(image_path, corrected)
        logger.info("Imagen rotada corregida guardada: %s", image_path)

    return image_path


def preprocess_image(image_path: str) -> np.ndarray:
    """
    Lee una imagen y aplica preprocesamiento para mejorar resultados OCR.
    Retorna la imagen procesada como ndarray.

    Pipeline:
    1. Lectura de imagen
    2. Corrección de rotación 90° (documentos fotografiados de lado)
    3. Conversión a escala de grises
    4. Aumento de contraste (CLAHE)
    5. Eliminación de ruido
    """
    img = cv2.imread(image_path)

    if img is None:
        raise ValueError(f"No se pudo leer la imagen: {image_path}")

    if not PREPROCESS_ENABLED:
        logger.info("Preprocesamiento desactivado, retornando imagen original")
        return img

    logger.info("Aplicando preprocesamiento a: %s", image_path)

    # Corregir rotación 90° si el documento está de lado
    img = _detect_and_fix_rotation_90(img)

    processed = _to_grayscale(img)
    processed = _enhance_contrast(processed)
    processed = _denoise(processed)
    # No binarizar: la binarización agresiva destruye texto en documentos CamScanner

    # Convertir de vuelta a 3 canales (PaddleOCR espera BGR o RGB)
    processed = cv2.cvtColor(processed, cv2.COLOR_GRAY2BGR)

    logger.info("Preprocesamiento completado")
    return processed


def _detect_and_fix_rotation_90(img: np.ndarray) -> np.ndarray:
    """
    Detecta si la imagen está rotada 90° (documento fotografiado de lado)
    y la corrige automáticamente.

    Usa análisis de líneas: si la mayoría de líneas detectadas son verticales
    (texto rotado 90°), rota la imagen para que el texto quede horizontal.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)

    lines = cv2.HoughLinesP(
        edges, rho=1, theta=np.pi / 180,
        threshold=80, minLineLength=50, maxLineGap=10,
    )

    if lines is None or len(lines) < 5:
        return img

    horizontal_count = 0
    vertical_count = 0

    for line in lines:
        x1, y1, x2, y2 = line[0]
        angle = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
        if angle < 30:  # Línea horizontal
            horizontal_count += 1
        elif angle > 60:  # Línea vertical
            vertical_count += 1

    total = horizontal_count + vertical_count
    if total == 0:
        return img

    vertical_ratio = vertical_count / total

    # Si más del 60% de las líneas son verticales → texto rotado 90°
    if vertical_ratio > 0.6:
        logger.info(
            "Rotación 90° detectada (vertical=%.0f%%, h=%d, v=%d). Corrigiendo...",
            vertical_ratio * 100, horizontal_count, vertical_count,
        )
        # Rotar 90° en sentido antihorario (documentos fotografiados girados a la derecha)
        img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    else:
        logger.info(
            "Orientación OK (vertical=%.0f%%, h=%d, v=%d)",
            vertical_ratio * 100, horizontal_count, vertical_count,
        )

    return img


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
