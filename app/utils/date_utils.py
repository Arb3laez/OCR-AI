"""
Utilidades para parsing y normalización de fechas en español.
Maneja formatos comunes en documentos colombianos.
"""

import re
from datetime import datetime, date, timedelta
from typing import Optional

# Meses en español -> número
MESES_ES = {
    "enero": 1, "febrero": 2, "marzo": 3, "abril": 4,
    "mayo": 5, "junio": 6, "julio": 7, "agosto": 8,
    "septiembre": 9, "octubre": 10, "noviembre": 11, "diciembre": 12,
    # Abreviaturas comunes
    "ene": 1, "feb": 2, "mar": 3, "abr": 4,
    "may": 5, "jun": 6, "jul": 7, "ago": 8,
    "sep": 9, "oct": 10, "nov": 11, "dic": 12,
}


def parse_fecha_texto_es(texto: str) -> Optional[str]:
    """
    Convierte texto como 'MARTES 10 DE JUNIO DE 2025' o '10 de junio de 2025'
    a formato 'YYYY-MM-DD'.
    """
    texto = texto.strip().lower()

    # Patrón: [día_semana] DD de MES de YYYY
    pattern = r"(\d{1,2})\s+de\s+(\w+)\s+de\s+(\d{4})"
    match = re.search(pattern, texto)
    if match:
        dia = int(match.group(1))
        mes_texto = match.group(2)
        anio = int(match.group(3))
        mes = MESES_ES.get(mes_texto)
        if mes:
            try:
                return date(anio, mes, dia).isoformat()
            except ValueError:
                return None

    return None


def parse_fecha_iso(texto: str) -> Optional[str]:
    """
    Intenta parsear una fecha en varios formatos comunes y devuelve YYYY-MM-DD.
    Formatos soportados:
    - YYYY-MM-DD
    - DD/MM/YYYY
    - DD-MM-YYYY
    - YYYY/MM/DD
    - DD.MM.YYYY
    """
    texto = texto.strip()

    formatos = [
        "%Y-%m-%d",
        "%d/%m/%Y",
        "%d-%m-%Y",
        "%Y/%m/%d",
        "%d.%m.%Y",
    ]

    for fmt in formatos:
        try:
            return datetime.strptime(texto, fmt).date().isoformat()
        except ValueError:
            continue

    return None


def parse_datetime_iso(texto: str) -> Optional[str]:
    """
    Intenta parsear fecha con hora.
    Formatos: 'YYYY-MM-DDTHH:MM:SS', 'DD/MM/YYYY HH:MM:SS', etc.
    Devuelve ISO 8601 string.
    """
    texto = texto.strip()

    formatos = [
        "%Y-%m-%dT%H:%M:%S",
        "%d/%m/%Y %H:%M:%S",
        "%Y-%m-%d %H:%M:%S",
        "%d-%m-%Y %H:%M:%S",
        "%d/%m/%Y %H:%M",
        "%Y-%m-%dT%H:%M",
    ]

    for fmt in formatos:
        try:
            return datetime.strptime(texto, fmt).isoformat()
        except ValueError:
            continue

    return None


def normalizar_fecha(texto: str) -> Optional[str]:
    """
    Intenta normalizar cualquier representación de fecha a YYYY-MM-DD.
    Prueba múltiples estrategias.
    """
    if not texto:
        return None

    # Primero intentar ISO directo
    result = parse_fecha_iso(texto)
    if result:
        return result

    # Intentar texto en español
    result = parse_fecha_texto_es(texto)
    if result:
        return result

    # Intentar extraer algo con regex genérico DD/MM/YYYY o similar
    match = re.search(r"(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{4})", texto)
    if match:
        d, m, y = int(match.group(1)), int(match.group(2)), int(match.group(3))
        # Heurística: si d > 12, asumimos DD/MM/YYYY
        if d > 12:
            try:
                return date(y, m, d).isoformat()
            except ValueError:
                pass
        # Si m > 12, asumimos MM/DD/YYYY
        elif m > 12:
            try:
                return date(y, d, m).isoformat()
            except ValueError:
                pass
        else:
            # Asumimos DD/MM/YYYY (convención colombiana)
            try:
                return date(y, m, d).isoformat()
            except ValueError:
                pass

    return None


def calcular_fecha_fin(fecha_inicio: str, dias: int) -> Optional[str]:
    """Calcula fecha_fin = fecha_inicio + (dias - 1) para validación."""
    try:
        inicio = date.fromisoformat(fecha_inicio)
        fin = inicio + timedelta(days=dias - 1)
        return fin.isoformat()
    except (ValueError, TypeError):
        return None
