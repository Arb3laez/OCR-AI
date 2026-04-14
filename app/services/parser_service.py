"""
Servicio de parsing / extracción de campos desde texto OCR.

Extrae SOLO los 6 campos del formulario de registro de incapacidad:
  1. origen (Tipo de incapacidad: General, Accidente de Trabajo, etc.)
  2. numero_certificado (Número de radicado)
  3. fecha_inicio (Fecha inicial)
  4. duracion_dias (Días de incapacidad)
  5. fecha_fin (Fecha final)
  6. diagnostico_principal (Diagnóstico CIE-10)

Usa regex genérico por PROXIMIDAD a labels (instantáneo, ~1ms).
"""

from __future__ import annotations

import re
import logging
from datetime import date, datetime
from typing import Optional

from app.schemas.incapacidad_schema import IncapacidadData
from app.utils.text_utils import normalizar_espacios

logger = logging.getLogger(__name__)

# =====================================================================
# Constantes
# =====================================================================

# Meses en español → número (incluye abreviaturas y errores OCR comunes)
_MESES: dict[str, int] = {
    "enero": 1, "ene": 1,
    "febrero": 2, "feb": 2,
    "marzo": 3, "mar": 3,
    "abril": 4, "abr": 4,
    "mayo": 5, "may": 5,
    "junio": 6, "jun": 6, "juni0": 6,
    "julio": 7, "jul": 7, "juli0": 7,
    "agosto": 8, "ago": 8, "agost0": 8,
    "septiembre": 9, "sep": 9, "sept": 9,
    "octubre": 10, "oct": 10,
    "noviembre": 11, "nov": 11,
    "diciembre": 12, "dic": 12,
}

# Números escritos en texto → dígito
_NUMEROS_TEXTO: dict[str, int] = {
    "uno": 1, "una": 1, "dos": 2, "tres": 3, "cuatro": 4, "cinco": 5,
    "seis": 6, "siete": 7, "ocho": 8, "nueve": 9, "diez": 10,
    "once": 11, "doce": 12, "trece": 13, "catorce": 14, "quince": 15,
    "dieciseis": 16, "dieciséis": 16, "diecisiete": 17, "dieciocho": 18,
    "diecinueve": 19, "veinte": 20, "veintiuno": 21, "veintidos": 22,
    "veintitrés": 23, "veintitres": 23, "veinticuatro": 24,
    "veinticinco": 25, "veintiseis": 26, "veintisiete": 27,
    "veintiocho": 28, "veintinueve": 29, "treinta": 30,
    "cuarenta": 40, "cincuenta": 50, "sesenta": 60, "noventa": 90,
}

# =====================================================================
# FUNCIÓN PRINCIPAL — Solo regex, sin LLM
# =====================================================================

def extraer_incapacidad(texto_ocr: str) -> tuple[IncapacidadData, list[str]]:
    """
    Extrae los 6 campos del formulario desde texto OCR usando regex.
    Sin fallback LLM — máxima velocidad.

    Retorna (IncapacidadData, lista_de_warnings).
    """
    warnings: list[str] = []
    flat = re.sub(r"\s+", " ", texto_ocr)

    data = IncapacidadData()

    # --- Número de radicado ---
    data.numero_certificado = _extraer_numero_certificado(flat)
    if not data.numero_certificado:
        warnings.append("No se pudo extraer numero_certificado")

    # --- Pre-extraer TODAS las fechas del documento ---
    fechas_info = _extraer_todas_las_fechas(flat)

    # --- Fechas inicio/fin ---
    data.fecha_inicio = _asignar_fecha(fechas_info, "inicio", flat)
    data.fecha_fin = _asignar_fecha(fechas_info, "fin", flat)

    # Post-proceso para fechas problemáticas (OCR tabular, ambas iguales, invertidas)
    if data.fecha_inicio and data.fecha_fin:
        if data.fecha_inicio == data.fecha_fin or data.fecha_inicio > data.fecha_fin:
            # Ambas resolvieron a la misma fecha o están invertidas.
            # Usar heurística: ordenar TODAS las fechas clínicas del documento.
            fechas_clinicas = sorted(set(
                f["fecha_iso"] for f in fechas_info
                if not f["tiene_hora"]
                and "expedici" not in f["contexto"]
                and "emisi" not in f["contexto"]
                and "recepci" not in f["contexto"]
                and "nac" not in f["contexto"]
                and "nacimiento" not in f["contexto"]
            ))
            if len(fechas_clinicas) >= 2:
                data.fecha_inicio = fechas_clinicas[0]
                data.fecha_fin = fechas_clinicas[-1]
            elif data.fecha_inicio > data.fecha_fin:
                data.fecha_inicio, data.fecha_fin = data.fecha_fin, data.fecha_inicio

    # --- Duración en días ---
    data.duracion_dias = _extraer_duracion(flat)

    # --- Diagnóstico principal ---
    data.diagnostico_principal = _extraer_diagnostico_principal(flat)

    # --- Tipo de incapacidad (origen) ---
    data.origen = _extraer_origen(flat)

    return data, warnings


# =====================================================================
# Helpers genéricos de PROXIMIDAD
# =====================================================================

def _buscar_cerca(
    flat: str,
    labels: list[str],
    patron_valor: str,
    max_dist: int = 80,
    buscar_antes: bool = True,
) -> Optional[str]:
    """
    Busca un patrón de valor cerca de CUALQUIERA de los labels dados.
    Prueba después (primer match) y antes (último match = más cercano).
    Retorna el primer grupo capturado, o None.
    """
    for label in labels:
        # Escapar pero permitir regex en el label si empieza con "(?:"
        if label.startswith("(?:"):
            label_pat = label
        else:
            label_pat = re.escape(label)

        for m_lab in re.finditer(label_pat, flat, re.IGNORECASE):
            # → Después del label (primer match = más cercano)
            zona = flat[m_lab.end():m_lab.end() + max_dist]
            m_val = re.search(patron_valor, zona, re.IGNORECASE)
            if m_val:
                return m_val.group(1) if m_val.lastindex else m_val.group(0)

            # → Antes del label (ÚLTIMO match = más cercano al label)
            if buscar_antes:
                inicio = max(0, m_lab.start() - max_dist)
                zona = flat[inicio:m_lab.start()]
                matches = list(re.finditer(patron_valor, zona, re.IGNORECASE))
                if matches:
                    m_val = matches[-1]  # El más cercano al label
                    return m_val.group(1) if m_val.lastindex else m_val.group(0)

    return None


def _buscar_fecha_dd_mm_yyyy_cerca(
    flat: str, labels: list[str], max_dist: int = 80,
) -> Optional[str]:
    """
    Busca DD/MM/YYYY o DD-MM-YYYY cerca de cualquier label.
    Si el label tiene separador (: =) después, busca SOLO después.
    Si no, compara distancias y prefiere ANTES (formato colombiano).
    Retorna YYYY-MM-DD.
    """
    patron = r"\d{2}[/\-]\d{2}[/\-]\d{4}"

    # Patrón ISO: YYYY-MM-DD
    patron_iso = r"\d{4}-\d{2}-\d{2}"

    # Patrón DD-MES_TEXTO-YYYY (ej: 09-SEP-2021)
    patron_mes_txt = r"(\d{1,2})-([A-Za-záéíóúñ]{3,12})-(\d{4})"

    for label in labels:
        label_pat = re.escape(label) if not label.startswith("(?:") else label

        for m_lab in re.finditer(label_pat, flat, re.IGNORECASE):
            zona_after = flat[m_lab.end():m_lab.end() + max_dist]

            # Probar DD-MES_TEXTO-YYYY primero (ej: 09-SEP-2021)
            m_mes_txt = re.search(patron_mes_txt, zona_after)
            if m_mes_txt:
                dia = int(m_mes_txt.group(1))
                mes = _resolver_mes(m_mes_txt.group(2).lower())
                anio = int(m_mes_txt.group(3))
                if mes:
                    try:
                        return date(anio, mes, dia).isoformat()
                    except ValueError:
                        pass

            # Detectar si hay separador justo después del label (: o =)
            has_sep = bool(re.match(r"\s*[:=]", zona_after))

            if has_sep:
                # Separador presente → valor está DESPUÉS del label
                # Probar ISO primero, luego DD/MM/YYYY
                m_iso = re.search(patron_iso, zona_after)
                m_after = re.search(patron, zona_after)
                if m_iso:
                    best_val = m_iso.group(0)
                    try:
                        parts = best_val.split("-")
                        return date(int(parts[0]), int(parts[1]), int(parts[2])).isoformat()
                    except (ValueError, IndexError):
                        pass
                if m_after:
                    best_val = m_after.group(0)
                else:
                    continue
            else:
                # Sin separador → buscar en ambas direcciones, tomar más cercano
                best_val: Optional[str] = None
                best_iso: Optional[str] = None
                best_dist = float("inf")

                # ISO después (closest match)
                m_iso = re.search(patron_iso, zona_after)
                if m_iso:
                    dist = m_iso.start()
                    if dist < best_dist:
                        try:
                            parts = m_iso.group(0).split("-")
                            candidate = date(int(parts[0]), int(parts[1]), int(parts[2])).isoformat()
                            best_dist = dist
                            best_iso = candidate
                        except (ValueError, IndexError):
                            pass

                # DD/MM/YYYY después
                m_after = re.search(patron, zona_after)
                if m_after:
                    dist = m_after.start()
                    if dist < best_dist:
                        best_dist = dist
                        best_val = m_after.group(0)
                        best_iso = None

                # Antes (último match = más cercano al label)
                zona_before = flat[max(0, m_lab.start() - max_dist):m_lab.start()]

                # ISO antes
                matches_iso_before = list(re.finditer(patron_iso, zona_before))
                if matches_iso_before:
                    last = matches_iso_before[-1]
                    dist = len(zona_before) - last.end()
                    if dist <= best_dist:
                        try:
                            parts = last.group(0).split("-")
                            candidate = date(int(parts[0]), int(parts[1]), int(parts[2])).isoformat()
                            best_dist = dist
                            best_iso = candidate
                            best_val = None
                        except (ValueError, IndexError):
                            pass

                matches_before = list(re.finditer(patron, zona_before))
                if matches_before:
                    last = matches_before[-1]
                    dist = len(zona_before) - last.end()
                    if dist <= best_dist:
                        best_dist = dist
                        best_val = last.group(0)
                        best_iso = None

                if best_iso:
                    return best_iso

            if best_val:
                sep = "/" if "/" in best_val else "-"
                try:
                    return datetime.strptime(best_val, f"%d{sep}%m{sep}%Y").date().isoformat()
                except ValueError:
                    pass

    return None


def _buscar_fecha_espanol_cerca(
    flat: str, labels: list[str], max_dist: int = 120,
) -> Optional[str]:
    """
    Busca fecha en español (ej: LUNES 16 DE JUNIO DE 2025) cerca de labels.
    Busca después y antes del label. Retorna YYYY-MM-DD o None.
    """
    # Detectar año por defecto
    anio_default: Optional[int] = None
    m_a = re.search(r"\bDE\s+(\d{4})\b", flat, re.IGNORECASE)
    if m_a:
        anio_c = int(m_a.group(1))
        if 2020 <= anio_c <= 2035:
            anio_default = anio_c

    dias_semana = r"(?:LUNES|MARTES|MI[EÉ]RCOLES|JUEVES|VIERNES|S[AÁ]BADO|DOMINGO)"
    patron_es = rf"(?:{dias_semana}\s+)?(\d{{1,2}})\s+DE\s+([A-ZÁÉÍÓÚÑ0-9]+)(?:\s+DE\s+(\d{{4}}))?"

    for label in labels:
        label_pat = re.escape(label) if not label.startswith("(?:") else label

        for m_lab in re.finditer(label_pat, flat, re.IGNORECASE):
            # → Después del label
            zona = flat[m_lab.end():m_lab.end() + max_dist]
            m_val = re.search(patron_es, zona, re.IGNORECASE)
            if m_val:
                fecha = _parsear_fecha_espanol_match(m_val, anio_default)
                if fecha:
                    return fecha

            # → Antes del label
            inicio = max(0, m_lab.start() - max_dist)
            zona = flat[inicio:m_lab.start()]
            # Buscar la ÚLTIMA fecha en español antes del label (la más cercana)
            matches = list(re.finditer(patron_es, zona, re.IGNORECASE))
            if matches:
                m_val = matches[-1]  # La más cercana al label
                fecha = _parsear_fecha_espanol_match(m_val, anio_default)
                if fecha:
                    return fecha

    return None


def _parsear_fecha_espanol_match(
    m: re.Match, anio_default: Optional[int],
) -> Optional[str]:
    """Parsea un match de fecha en español a YYYY-MM-DD."""
    dia = int(m.group(1))
    mes_txt = m.group(2).lower()
    anio_txt = m.group(3)

    mes = _resolver_mes(mes_txt)
    if not mes:
        return None

    anio = int(anio_txt) if anio_txt else (anio_default or datetime.now().year)
    try:
        return date(anio, mes, dia).isoformat()
    except ValueError:
        return None


# =====================================================================
# Extracción de TODAS las fechas del documento
# =====================================================================

def _extraer_todas_las_fechas(flat: str) -> list[dict]:
    """
    Extrae TODAS las fechas del documento con posición y contexto.
    Soporta: DD/MM/YYYY, DD-MM-YYYY, "LUNES 16 DE JUNIO DE 2025", DD/mes/YYYY.
    """
    resultados: list[dict] = []

    # Detectar año por defecto buscando "DE YYYY" en el texto
    anio_default: Optional[int] = None
    for m_a in re.finditer(r"\bDE\s+(\d{4})\b", flat, re.IGNORECASE):
        anio_candidate = int(m_a.group(1))
        if 2020 <= anio_candidate <= 2035:
            anio_default = anio_candidate
            break

    # ── DD/MM/YYYY [HH:MM:SS] ──
    for m in re.finditer(r"(\d{2}/\d{2}/\d{4})(?:\s+(\d{2}:\d{2}(?::\d{2})?))?", flat):
        fecha_str = m.group(1)
        hora_str = m.group(2)
        try:
            dt = datetime.strptime(fecha_str, "%d/%m/%Y")
            contexto = flat[max(0, m.start() - 80):m.end() + 80].lower()
            iso = dt.date().isoformat()
            datetime_iso = iso
            if hora_str and len(hora_str) == 8:
                try:
                    datetime_iso = datetime.strptime(
                        f"{fecha_str} {hora_str}", "%d/%m/%Y %H:%M:%S"
                    ).isoformat()
                except ValueError:
                    pass
            resultados.append({
                "fecha_iso": iso,
                "datetime_iso": datetime_iso,
                "pos": m.start(),
                "contexto": contexto,
                "tiene_hora": hora_str is not None,
            })
        except ValueError:
            pass

    # ── DD-MM-YYYY ──
    for m in re.finditer(r"(\d{2})-(\d{2})-(\d{4})", flat):
        # Evitar duplicados con fechas ya encontradas en formato /
        pos = m.start()
        if any(abs(f["pos"] - pos) < 5 for f in resultados):
            continue
        try:
            dt = date(int(m.group(3)), int(m.group(2)), int(m.group(1)))
            contexto = flat[max(0, m.start() - 80):m.end() + 80].lower()
            resultados.append({
                "fecha_iso": dt.isoformat(),
                "datetime_iso": dt.isoformat(),
                "pos": m.start(),
                "contexto": contexto,
                "tiene_hora": False,
            })
        except ValueError:
            pass

    # ── Fechas en español: [DÍA_SEMANA] DD DE MES [DE YYYY] ──
    dias_semana = r"(?:LUNES|MARTES|MI[EÉ]RCOLES|JUEVES|VIERNES|S[AÁ]BADO|DOMINGO)"
    pat_es = rf"(?:{dias_semana}\s+)?(\d{{1,2}})\s+DE\s+([A-ZÁÉÍÓÚÑ0-9]+)(?:\s+DE\s+(\d{{4}}))?"
    for m in re.finditer(pat_es, flat, re.IGNORECASE):
        dia = int(m.group(1))
        mes_txt = m.group(2).lower()
        anio_txt = m.group(3)
        mes = _resolver_mes(mes_txt)
        if mes:
            anio = int(anio_txt) if anio_txt else (anio_default or datetime.now().year)
            try:
                dt = date(anio, mes, dia)
                contexto = flat[max(0, m.start() - 80):m.end() + 80].lower()
                resultados.append({
                    "fecha_iso": dt.isoformat(),
                    "datetime_iso": dt.isoformat(),
                    "pos": m.start(),
                    "contexto": contexto,
                    "tiene_hora": False,
                })
            except ValueError:
                pass

    # ── DD-MES_TEXTO-YYYY (ej: 09-SEP-2021, 15-SEP-2021) ──
    for m in re.finditer(r"(\d{1,2})[\-]([A-Za-záéíóúñ]{3,12})[\-](\d{4})", flat):
        dia = int(m.group(1))
        mes = _resolver_mes(m.group(2).lower())
        anio = int(m.group(3))
        if mes:
            pos = m.start()
            if any(abs(f["pos"] - pos) < 5 for f in resultados):
                continue
            try:
                dt = date(anio, mes, dia)
                contexto = flat[max(0, m.start() - 80):m.end() + 80].lower()
                resultados.append({
                    "fecha_iso": dt.isoformat(),
                    "datetime_iso": dt.isoformat(),
                    "pos": m.start(),
                    "contexto": contexto,
                    "tiene_hora": False,
                })
            except ValueError:
                pass

    # ── DD/mes_texto/YYYY (ej: 10/jun/2025) ──
    for m in re.finditer(r"(\d{1,2})/([a-záéíóúñ]{3,12})/(\d{4})", flat, re.IGNORECASE):
        dia = int(m.group(1))
        mes = _resolver_mes(m.group(2).lower())
        anio = int(m.group(3))
        if mes:
            try:
                dt = date(anio, mes, dia)
                contexto = flat[max(0, m.start() - 80):m.end() + 80].lower()
                resultados.append({
                    "fecha_iso": dt.isoformat(),
                    "datetime_iso": dt.isoformat(),
                    "pos": m.start(),
                    "contexto": contexto,
                    "tiene_hora": False,
                })
            except ValueError:
                pass

    # ── YYYY-MM-DD (formato ISO) ──
    for m in re.finditer(r"(\d{4})-(\d{2})-(\d{2})", flat):
        pos = m.start()
        if any(abs(f["pos"] - pos) < 5 for f in resultados):
            continue
        try:
            dt = date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            contexto = flat[max(0, m.start() - 80):m.end() + 80].lower()
            resultados.append({
                "fecha_iso": dt.isoformat(),
                "datetime_iso": dt.isoformat(),
                "pos": m.start(),
                "contexto": contexto,
                "tiene_hora": False,
            })
        except ValueError:
            pass

    return resultados


def _resolver_mes(mes_txt: str) -> Optional[int]:
    """Resuelve texto de mes a número, manejando errores OCR."""
    mes_txt = mes_txt.lower().strip()

    # Directa
    if mes_txt in _MESES:
        return _MESES[mes_txt]

    # OCR: dígito final → letra (ej: "juni0" → "junio")
    limpio = re.sub(r"0$", "o", mes_txt)
    if limpio in _MESES:
        return _MESES[limpio]

    # Prefijo (min 3 chars)
    if len(mes_txt) >= 3:
        for nombre, num in _MESES.items():
            if len(nombre) >= 3 and nombre.startswith(mes_txt[:3]):
                return num

    return None


def _asignar_fecha(
    fechas_info: list[dict], tipo: str, flat: str,
) -> Optional[str]:
    """
    Asigna fecha al campo basándose en proximidad a labels.
    Busca DD/MM/YYYY y fechas en español cerca de labels conocidos.
    tipo: 'generacion', 'inicio', 'fin'.
    """
    # ── Labels por tipo (múltiples aliases, orden de prioridad) ──
    labels_map = {
        "generacion": [
            "Fecha de Expedición", "Fecha Expedición", "Expedición",
            "Fecha de Expedicion", "Fecha Expedicion", "Expedicion",
            "Fecha Generación", "Fecha Generacion", "Generacion",
            "Fecha Emisión", "Fecha Emision", "Emisión", "Emision",
        ],
        "inicio": [
            "Fecha Inicio", "Fecha de Inicio", "Fecha inicio incapacidad",
            "Inicio Incapacidad", "Desde", "Fecha Desde",
            "Inicio de la incapacidad",
            "(?:^|\\s)Inicio(?=\\s*:)",  # "Inicio:" solo (Trauma Medical Center) — no consume el ":"
        ],
        "fin": [
            # Labels más largos PRIMERO (evita match parcial de "Fecha Fin" en "Fecha Final")
            "Fecha fin incapacidad", "Fin de la incapacidad",
            "Fecha de Terminación", "Fecha Terminación",
            "Fecha de Terminacion", "Fecha Terminacion",
            "Fecha Final", "Fecha de Fin",
            "Fecha Fin",  # Después de "Fecha Final" para evitar substring match
            "Fecha Hasta", "Hasta",
            "Terminación", "Terminacion", "Vencimiento",
            "(?:^|\\s)Fin(?=\\s*:)",  # "Fin:" solo (Trauma Medical Center) — no consume el ":"
        ],
    }

    labels = labels_map.get(tipo, [])

    # ── Paso 1: Buscar DD/MM/YYYY directamente cerca del label ──
    fecha_directa = _buscar_fecha_dd_mm_yyyy_cerca(flat, labels, max_dist=80)
    if fecha_directa:
        if tipo == "generacion":
            # Si la fecha tiene hora, retornar con datetime completo
            for f in fechas_info:
                if f["fecha_iso"] == fecha_directa and f["tiene_hora"]:
                    return f["datetime_iso"]
        return fecha_directa

    # ── Paso 2: Buscar fechas en español cerca del label ──
    fecha_espanol = _buscar_fecha_espanol_cerca(flat, labels, max_dist=120)
    if fecha_espanol:
        return fecha_espanol

    # ── Paso 3: Heurísticas de fallback ──
    if tipo == "generacion":
        # Usar primera fecha con hora (típica de generación)
        for f in fechas_info:
            if f["tiene_hora"]:
                return f["datetime_iso"]

    # Para inicio/fin: ordenar fechas clínicas (sin hora, sin expedición/recepción/nacimiento)
    fechas_clinicas = [
        f for f in fechas_info
        if not f["tiene_hora"]
        and "expedici" not in f["contexto"]
        and "emisi" not in f["contexto"]
        and "recepci" not in f["contexto"]
        and "nac" not in f["contexto"]
        and "nacimiento" not in f["contexto"]
    ]

    if tipo == "inicio" and len(fechas_clinicas) >= 1:
        sorted_f = sorted(fechas_clinicas, key=lambda x: x["fecha_iso"])
        return sorted_f[0]["fecha_iso"]

    if tipo == "fin" and len(fechas_clinicas) >= 2:
        sorted_f = sorted(fechas_clinicas, key=lambda x: x["fecha_iso"])
        return sorted_f[-1]["fecha_iso"]

    return None


# =====================================================================
# Funciones de extracción individuales
# =====================================================================

def _extraer_numero_certificado(flat: str) -> Optional[str]:
    """Extrae número de certificado/incapacidad con múltiples patrones.
    Excluye NIT, CC/cédula, teléfono y código de habilitación."""

    # Pre-extraer números a excluir (CC, NIT, teléfono, código habilitación)
    _numeros_excluidos: set[str] = set()

    # CC / Cédula: "CC 1042436118", "Documento CC 1042436118", "Cédula 1042436118"
    for m_cc in re.finditer(r"(?:CC|C[eé]dula|Documento)\s*:?\s*(\d{5,15})", flat, re.IGNORECASE):
        _numeros_excluidos.add(m_cc.group(1))

    # NIT: "Nit: 901937607", "NIT 800088702"
    for m_nit in re.finditer(r"NIT\s*:?\s*(\d{5,15})", flat, re.IGNORECASE):
        _numeros_excluidos.add(m_nit.group(1))

    # Teléfono: "Teléfono: 3856084", "MOVIL 3184754105", "Tel 3184754105"
    for m_tel in re.finditer(r"(?:Tel[eé]fono|Tel|M[oó]vil|Celular)\s*:?\s*(\d{5,15})", flat, re.IGNORECASE):
        _numeros_excluidos.add(m_tel.group(1))

    # Código de habilitación: "Código De Habilitación: 080010570801"
    for m_hab in re.finditer(r"(?:C[oó]digo\s+(?:De\s+)?Habilitaci[oó]n)\s*:?\s*(\d{5,20})", flat, re.IGNORECASE):
        _numeros_excluidos.add(m_hab.group(1))

    patrones = [
        # "Nro De Incapacidad 0010627" / "Nro. De Incapacidad 0010627"
        r"(?:Nro|No|N[uú]mero)\.?\s*(?:De\s+|de\s+)?(?:Incapacidad|Certificado|Licencia)\s*(\d{5,15})",
        # "Nro. 0 - 41054115" / "Nro 41054115" / "No. 41054115"
        r"(?:Nro|No|N[uú]mero)\.?\s*(?:\d\s*[-–]\s*)?(\d{5,15})",
        # "2364683 Nro Incapacidad" (número ANTES del label)
        r"(\d{5,15})\s*(?:Nro|No|N[uú]mero)\.?\s*(?:Incapacidad|certificado|Licencia)",
        # "Incapacidad No 12345"
        r"(?:Incapacidad|Certificado|Licencia)\s*(?:Nro|No|N[uú]mero)?\.?\s*[:\s]*(\d{5,15})",
        # "Autorización 12345" / "No. de Autorización 12345" / "No De Autorización 12345"
        r"(?:No\.?\s*(?:[Dd]e\s*)?)?Autorizaci[oó]n\s*(\d{5,15})",
        # "Radicado 12345" / "Radicado: 12345"
        r"[Rr]adicado\s*:?\s*(\d{5,15})",
        # Genérico: después de "certificado" + algo + dígitos
        r"(?:certificado|incapacidad|licencia)[^0-9]{0,40}?(\d{5,12})",
    ]

    for pat in patrones:
        m = re.search(pat, flat, re.IGNORECASE)
        if m:
            valor = m.group(1)
            # Verificar que NO sea CC, NIT, teléfono o código de habilitación
            if valor not in _numeros_excluidos:
                return valor

    return None


def _extraer_diagnostico_principal(flat: str) -> Optional[str]:
    """
    Extrae diagnóstico principal (código CIE-10).
    Soporta: "O200", "K800", "Z352", OCR "0200"→"O200".
    """
    # ── Labels específicos: "Diagnóstico principal K800" / "Diagnóstico principal B3" ──
    m_p = re.search(r"[Dd]iagn[oó]stico\s*[Pp]rincipal[\s:]*([A-Z]\d{1,4}(?:\.\d{1,2})?)", flat)
    if m_p:
        return m_p.group(1).upper()

    # ── "Diagnóstico K800" / "Dx: K800" / "CIE: K800" / "Diagnostico B3" ──
    m = re.search(
        r"(?:[Dd]iagn[oó]stico|[Dd]x|CIE)[\s:]*([A-Z]\d{1,4}(?:\.\d{1,2})?)",
        flat,
    )
    if m:
        return m.group(1).upper()

    # ── Delimitar zona de diagnósticos y buscar códigos CIE-10 ──
    m_diag = re.search(r"[Dd]iagn[oó]stico", flat)
    zona = flat[max(0, m_diag.start() - 150):m_diag.end() + 150] if m_diag else flat

    codigos_validos = re.findall(r"\b([A-Z]\d{1,4}(?:\.\d{1,2})?)\b", zona)
    if codigos_validos:
        return codigos_validos[0]

    # OCR: "0200" → "O200" (el OCR confunde O con 0)
    codigos_ocr = re.findall(r"\b(0\d{3})\b", zona)
    if codigos_ocr:
        return "O" + codigos_ocr[0][1:]

    return None


def _extraer_origen(flat: str) -> Optional[str]:
    """Extrae origen/contingencia de la incapacidad."""
    # ── Paso 0: Códigos numéricos: "6- Accidente de Transito", "1- General" ──
    _CODIGOS_ORIGEN = {
        "1": "ENFERMEDAD GENERAL",
        "2": "ACCIDENTE DE TRABAJO",
        "3": "ENFERMEDAD LABORAL",
        "4": "LICENCIA DE MATERNIDAD",
        "5": "LICENCIA DE PATERNIDAD",
        "6": "ACCIDENTE DE TRANSITO",
    }
    m_codigo = re.search(
        r"(?:[Oo]rigen|[Cc]ontingencia|[Cc]ausa)\s*:?\s*(\d)\s*[-–.]\s*([A-ZÁÉÍÓÚÑa-záéíóúñ\s]{2,40})",
        flat,
    )
    if m_codigo:
        codigo = m_codigo.group(1)
        if codigo in _CODIGOS_ORIGEN:
            return _CODIGOS_ORIGEN[codigo]

    # ── Paso 0a: "Presunto origen ... Comun" / "origen ... Comun" ──
    m_origen = re.search(
        r"(?:Presunto\s+)?[Oo]rigen(?:\s+de\s+la\s+incapacidad)?\s*:?\s+([A-ZÁÉÍÓÚÑa-záéíóúñ]+)",
        flat,
    )
    if m_origen:
        val = m_origen.group(1).upper()
        if val in ("COMUN", "COMÚN", "GENERAL"):
            return "ENFERMEDAD GENERAL"
        if val in ("LABORAL", "TRABAJO", "PROFESIONAL"):
            return "ACCIDENTE DE TRABAJO"
        if val in ("TRANSITO", "TRÁNSITO"):
            return "ACCIDENTE DE TRANSITO"
        if val in ("MATERNIDAD",):
            return "LICENCIA DE MATERNIDAD"
        if val in ("PATERNIDAD",):
            return "LICENCIA DE PATERNIDAD"

    # ── Paso 0b: "Contingencia" seguido de valor corto conocido ──
    m_cont = re.search(
        r"[Cc]ontingencia\s*:?\s*([A-ZÁÉÍÓÚÑa-záéíóúñ\s]{2,40}?)(?:\s{2}|,|\.|Fecha|Seguridad|Diagnostico|Prorroga|$)",
        flat,
    )
    if m_cont:
        val_cont = normalizar_espacios(m_cont.group(1)).upper()
        # Solo aceptar si es un tipo de origen conocido (NO descripción médica)
        _ORIGENES_VALIDOS = {
            "ENFERMEDAD GENERAL", "GENERAL", "COMUN", "COMÚN",
            "ACCIDENTE DE TRABAJO", "LABORAL", "TRABAJO",
            "ACCIDENTE DE TRANSITO", "TRANSITO", "TRÁNSITO",
            "ENFERMEDAD LABORAL", "PROFESIONAL",
            "LICENCIA DE MATERNIDAD", "MATERNIDAD",
            "LICENCIA DE PATERNIDAD", "PATERNIDAD",
        }
        if val_cont in _ORIGENES_VALIDOS:
            if val_cont in ("COMUN", "COMÚN", "GENERAL"):
                return "ENFERMEDAD GENERAL"
            if val_cont in ("LABORAL", "TRABAJO"):
                return "ACCIDENTE DE TRABAJO"
            if val_cont in ("TRANSITO", "TRÁNSITO"):
                return "ACCIDENTE DE TRANSITO"
            if val_cont in ("PROFESIONAL",):
                return "ENFERMEDAD LABORAL"
            if val_cont in ("MATERNIDAD",):
                return "LICENCIA DE MATERNIDAD"
            if val_cont in ("PATERNIDAD",):
                return "LICENCIA DE PATERNIDAD"
            return val_cont

    # ── Paso 0c: "Causa que motiva la atención" / "Motivo que origina la consulta" ──
    m_causa = re.search(
        r"(?:[Cc]ausa\s+(?:que\s+)?motiva|[Mm]otivo\s+(?:que\s+)?origina|[Mm]otivo\s+de\s+(?:la\s+)?(?:consulta|atenci[oó]n))\s*(?:la\s+)?(?:atenci[oó]n|consulta)?\s*:?\s*([A-ZÁÉÍÓÚÑa-záéíóúñ\s]{2,50}?)(?:\s{2}|\.|\n|$)",
        flat,
    )
    if m_causa:
        val_causa = normalizar_espacios(m_causa.group(1)).upper()
        if "TRANSITO" in val_causa or "TRÁNSITO" in val_causa:
            return "ACCIDENTE DE TRANSITO"
        if "TRABAJO" in val_causa or "LABORAL" in val_causa:
            return "ACCIDENTE DE TRABAJO"
        if "GENERAL" in val_causa or "COMUN" in val_causa or "COMÚN" in val_causa:
            return "ENFERMEDAD GENERAL"
        if "MATERNIDAD" in val_causa:
            return "LICENCIA DE MATERNIDAD"
        if "PATERNIDAD" in val_causa:
            return "LICENCIA DE PATERNIDAD"

    # ── Paso 1: Búsqueda directa de frases conocidas ──
    if re.search(r"ENFERMEDAD\s+GENERAL", flat, re.IGNORECASE):
        return "ENFERMEDAD GENERAL"
    if re.search(r"ENFERMEDAD\s+(?:Origen\s+)?GENERAL", flat, re.IGNORECASE):
        return "ENFERMEDAD GENERAL"
    if re.search(r"(?:Origen|Contingencia)\s*:?\s*ENFERMEDAD\s+GENERAL", flat, re.IGNORECASE):
        return "ENFERMEDAD GENERAL"
    if re.search(r"ENFERMEDAD\b.{0,30}\bGENERAL\b", flat, re.IGNORECASE):
        return "ENFERMEDAD GENERAL"

    if re.search(r"ACCIDENTE\s*(?:DE\s*)?TRABAJO", flat, re.IGNORECASE):
        return "ACCIDENTE DE TRABAJO"
    if re.search(r"ENFERMEDAD\s*(?:PROFESIONAL|LABORAL)", flat, re.IGNORECASE):
        return "ENFERMEDAD LABORAL"
    if re.search(r"ACCIDENTE\s*(?:DE\s*)?TR[AÁ]NSITO", flat, re.IGNORECASE):
        return "ACCIDENTE DE TRANSITO"
    if re.search(r"LICENCIA\s*(?:DE\s*)?MATERNIDAD", flat, re.IGNORECASE):
        return "LICENCIA DE MATERNIDAD"
    if re.search(r"LICENCIA\s*(?:DE\s*)?PATERNIDAD", flat, re.IGNORECASE):
        return "LICENCIA DE PATERNIDAD"
    # "Maternidad" / "Paternidad" sueltos en el texto
    if re.search(r"\bMATERNIDAD\b", flat, re.IGNORECASE):
        return "LICENCIA DE MATERNIDAD"
    if re.search(r"\bPATERNIDAD\b", flat, re.IGNORECASE):
        return "LICENCIA DE PATERNIDAD"

    # ── Paso 2: Labels genéricos (solo si el valor es un origen conocido) ──
    labels = ["Origen", "Tipo contingencia"]
    val = _buscar_cerca(
        flat, labels,
        r"([A-ZÁÉÍÓÚÑ][A-ZÁÉÍÓÚÑ\s]{5,40}?)(?:\s{2}|Fecha|Tipo|\n|$)",
        max_dist=60, buscar_antes=False,
    )
    if val:
        cleaned = normalizar_espacios(val).upper()
        if "COMUN" in cleaned or "COMÚN" in cleaned:
            return "ENFERMEDAD GENERAL"
        if "GENERAL" in cleaned:
            return "ENFERMEDAD GENERAL"
        if "TRABAJO" in cleaned or "LABORAL" in cleaned:
            return "ACCIDENTE DE TRABAJO"
        if "TRANSITO" in cleaned or "TRÁNSITO" in cleaned:
            return "ACCIDENTE DE TRANSITO"
        if "MATERNIDAD" in cleaned:
            return "LICENCIA DE MATERNIDAD"
        if "PATERNIDAD" in cleaned:
            return "LICENCIA DE PATERNIDAD"
        return cleaned

    # ── Paso 3: Inferir origen cuando no hay campo explícito ──
    # Si el documento dice "Enfermedad N/A" o no tiene campo de origen,
    # pero tiene campos de incapacidad, asumir ENFERMEDAD GENERAL
    if re.search(r"[Ee]nfermedad\s+N/?A", flat):
        return "ENFERMEDAD GENERAL"

    # Si hay incapacidad médica pero no se identificó origen específico
    if re.search(r"(?:[Ii]ncapacidad|[Cc]ertificado)\s+(?:m[eé]dica|de\s+incapacidad)", flat, re.IGNORECASE):
        return "ENFERMEDAD GENERAL"

    return None


def _extraer_duracion(flat: str) -> Optional[int]:
    """Extrae duración en días (número o texto escrito)."""
    # ── Paso 1 (máxima prioridad): "Duracion SIETE" / "Duracion 7" ──
    # Busca la palabra/número justo DESPUÉS de "Duración/Duracion"
    m = re.search(r"[Dd]uraci[oó]n\s+(\w+)", flat)
    if m:
        val = m.group(1).strip()
        if val.isdigit():
            dias = int(val)
            if 1 <= dias <= 365:
                return dias
        dias = _NUMEROS_TEXTO.get(val.lower())
        if dias and 1 <= dias <= 365:
            return dias

    # ── Paso 2: "Dias de Incapacidad 10" / "10 Dias de Incapacidad" / "Dias: 11" ──
    m = re.search(r"[Dd][ií]as\s*(?:de\s+)?[Ii]ncapacidad[\s:=]+(\d{1,3})\b", flat)
    if m:
        dias = int(m.group(1))
        if 1 <= dias <= 365:
            return dias

    m = re.search(r"\b(\d{1,3})\s+[Dd][ií]as\s*(?:de\s*)?[Ii]ncapacidad", flat)
    if m:
        dias = int(m.group(1))
        if 1 <= dias <= 365:
            return dias

    # "Dias: 11" / "Días: 11" / "Dias 30" (genérico con o sin separador)
    m = re.search(r"\b[Dd][ií]as\s*[:=]\s*(\d{1,3})\b", flat)
    if m:
        dias = int(m.group(1))
        if 1 <= dias <= 365:
            return dias

    # "Días 30" / "Dias 30" (sin separador, justo después del label)
    m = re.search(r"\b[Dd][ií]as\s+(\d{1,3})\b", flat)
    if m:
        dias = int(m.group(1))
        if 1 <= dias <= 365:
            return dias

    # ── Paso 2b: "Total dias" + número en zona cercana (puede haber labels entre medio) ──
    m = re.search(r"[Tt]otal\s*[Dd][ií]as", flat)
    if m:
        zona = flat[m.end():m.end() + 80]
        # Eliminar fechas: ISO, DD/MM/YYYY, DD-MM-YYYY, DD-MES-YYYY
        zona_limpia = re.sub(r"\d{4}-\d{2}-\d{2}", " ", zona)
        zona_limpia = re.sub(r"\d{2}[/\-]\d{2}[/\-]\d{4}", " ", zona_limpia)
        zona_limpia = re.sub(r"\d{1,2}-[A-Za-záéíóúñ]{3,12}-\d{4}", " ", zona_limpia)
        # Eliminar fechas en español (ej: "20 de feb", "15 de junio de 2026")
        zona_limpia = re.sub(r"\d{1,2}\s+de\s+[a-záéíóúñ]+", " ", zona_limpia, flags=re.IGNORECASE)
        # Eliminar códigos CIE (ej: H03, B3)
        zona_limpia = re.sub(r"[A-Z]\d{1,4}", " ", zona_limpia)
        # Buscar primer número aislado de 1-3 dígitos
        m_num = re.search(r"\b(\d{1,3})\b", zona_limpia)
        if m_num:
            val = int(m_num.group(1))
            if 1 <= val <= 365:
                return val

    # ── Paso 3: Búsqueda genérica por proximidad a labels ──
    labels = [
        "Duración", "Duracion",
        "Cantidad de días", "Cantidad de dias",
        "Total días", "Total dias",
        "No. Días", "No. Dias", "Num Dias",
    ]

    # Primero texto escrito cerca de labels
    val_txt = _buscar_cerca(flat, labels, r"\b([A-ZÁÉÍÓÚÑ]{3,15})\b", max_dist=30)
    if val_txt:
        dias = _NUMEROS_TEXTO.get(val_txt.lower())
        if dias and 1 <= dias <= 365:
            return dias

    # Luego número aislado cerca de labels
    val = _buscar_cerca(flat, labels, r"\b(\d{1,3})\b", max_dist=30)
    if val and val.isdigit():
        dias = int(val)
        if 1 <= dias <= 365:
            return dias

    return None


