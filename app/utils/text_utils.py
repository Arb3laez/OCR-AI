"""
Utilidades de limpieza y normalización de texto OCR.
Maneja errores comunes de reconocimiento, caracteres basura, espaciado.
"""

import re
from typing import Optional


def limpiar_texto_ocr(texto: str) -> str:
    """Limpieza básica de texto obtenido por OCR."""
    # Reemplazar múltiples espacios por uno
    texto = re.sub(r"\s+", " ", texto)
    # Eliminar caracteres de control
    texto = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", texto)
    return texto.strip()


def normalizar_espacios(texto: str) -> str:
    """Normaliza espacios múltiples y strips."""
    return re.sub(r"\s+", " ", texto).strip()


def limpiar_numero_documento(texto: str) -> Optional[str]:
    """
    Extrae solo dígitos de un string que debería ser un número de documento.
    Corrige confusiones OCR comunes: O->0, l->1, I->1.
    """
    if not texto:
        return None

    # Correcciones OCR comunes antes de extraer dígitos
    texto = texto.replace("O", "0").replace("o", "0")
    texto = texto.replace("l", "1").replace("I", "1")
    texto = texto.replace(" ", "").replace(".", "").replace(",", "")

    digits = re.sub(r"[^\d]", "", texto)
    return digits if digits else None


def extraer_valor_despues_de(texto: str, label: str, max_chars: int = 200) -> Optional[str]:
    """
    Busca un label en el texto y retorna el contenido que sigue.
    Útil para patrones tipo 'Label: Valor'.
    """
    pattern = re.escape(label) + r"[:\s]*(.{1," + str(max_chars) + r"}?)(?:\n|$)"
    match = re.search(pattern, texto, re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return None


def es_codigo_cie(texto: str) -> bool:
    """
    Verifica si un texto parece un código CIE-10.
    Patrón: letra + 2-4 dígitos, opcionalmente con punto.
    Ejemplos válidos: J0200, A09, M54.5
    """
    return bool(re.match(r"^[A-Z]\d{2,4}\.?\d*$", texto.strip(), re.IGNORECASE))


def convertir_si_no_a_bool(texto: str) -> Optional[bool]:
    """Convierte S/N, SI/NO, True/False a booleano."""
    if not texto:
        return None
    texto = texto.strip().upper()
    if texto in ("S", "SI", "SÍ", "TRUE", "1", "Y", "YES"):
        return True
    if texto in ("N", "NO", "FALSE", "0"):
        return False
    return None


def reconstruir_texto_ocr(ocr_result: list) -> str:
    """
    Reconstruye texto legible a partir del resultado de PaddleOCR.
    PaddleOCR retorna: [[[box], (text, confidence)], ...]

    Ordena por posición vertical (y) y luego horizontal (x) para
    reconstruir el orden de lectura natural.
    """
    if not ocr_result:
        return ""

    lines: list[tuple[float, float, str]] = []

    for item in ocr_result:
        if len(item) < 2:
            continue
        box = item[0]
        text_info = item[1]

        if isinstance(text_info, tuple) and len(text_info) >= 1:
            text = str(text_info[0])
        else:
            text = str(text_info)

        # Coordenada Y promedio del box (para ordenar por línea)
        y_avg = sum(point[1] for point in box) / len(box)
        # Coordenada X mínima (para ordenar dentro de la línea)
        x_min = min(point[0] for point in box)

        lines.append((y_avg, x_min, text))

    # Agrupar por líneas (umbral de 30px para 300 DPI)
    lines.sort(key=lambda x: (x[0], x[1]))

    reconstructed = []
    current_line_texts = []
    current_y = -999

    for y_avg, x_min, text in lines:
        if abs(y_avg - current_y) > 30:
            if current_line_texts:
                reconstructed.append(" ".join(current_line_texts))
            current_line_texts = [text]
            current_y = y_avg
        else:
            current_line_texts.append(text)

    if current_line_texts:
        reconstructed.append(" ".join(current_line_texts))

    return "\n".join(reconstructed)


def calcular_confianza_promedio(ocr_result: list) -> Optional[float]:
    """
    Calcula la confianza promedio de todas las detecciones OCR.
    Retorna un float entre 0 y 1, o None si no hay datos.
    """
    if not ocr_result:
        return None

    scores = []
    for item in ocr_result:
        if len(item) >= 2:
            text_info = item[1]
            if isinstance(text_info, tuple) and len(text_info) >= 2:
                scores.append(float(text_info[1]))

    if not scores:
        return None

    return round(sum(scores) / len(scores), 4)
