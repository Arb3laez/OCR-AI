"""
Servicio cliente para Ollama LLM.
Se usa como FALLBACK cuando el parser regex no logra extraer campos críticos.
Envía texto OCR al modelo y recibe JSON estructurado.
"""

import json
import logging
from typing import Optional

import requests

from app.config import OLLAMA_URL, OLLAMA_MODEL

logger = logging.getLogger(__name__)

# Timeout para la llamada al LLM (segundos)
_TIMEOUT = 120  # 2 minutos

# Descripciones de campos para el prompt del LLM
_CAMPO_DESCRIPCIONES: dict[str, str] = {
    "numero_certificado": (
        "Número del certificado o incapacidad "
        "(busca Nro, No, Número, Autorización seguido de dígitos)"
    ),
    "afiliado_documento": (
        "Número de cédula/documento del paciente "
        "(busca CC, CE, TI seguido de dígitos)"
    ),
    "afiliado_nombre": (
        "Nombre completo del paciente/afiliado "
        "(nombre y apellidos en mayúsculas)"
    ),
    "fecha_inicio": (
        "Fecha de INICIO de la incapacidad. "
        "IMPORTANTE: En Colombia las fechas son DD/MM/YYYY (día/mes/año). "
        "Devuelve en formato YYYY-MM-DD"
    ),
    "fecha_fin": (
        "Fecha de FIN/terminación de la incapacidad. "
        "IMPORTANTE: En Colombia las fechas son DD/MM/YYYY (día/mes/año). "
        "Devuelve en formato YYYY-MM-DD"
    ),
    "duracion_dias": (
        "Duración en días de la incapacidad (número entero). "
        "Puede estar escrito como texto: SIETE=7, DIEZ=10, etc."
    ),
    "diagnostico_principal": (
        "Código CIE-10 del diagnóstico principal "
        "(1 letra mayúscula + 2-4 dígitos, ej: K800, O200, Z352). "
        "Si ves '0200' es OCR confundiendo O con 0: corrige a 'O200'"
    ),
    "eps": "Nombre de la EPS (Entidad Promotora de Salud)",
    "nit_eps": "NIT de la EPS (solo dígitos, sin puntos ni guiones, 9 dígitos)",
    "origen": (
        "Origen: ENFERMEDAD GENERAL, ACCIDENTE DE TRABAJO, "
        "ENFERMEDAD LABORAL, LICENCIA DE MATERNIDAD, etc."
    ),
    "clasificacion": "Clasificación: INICIAL o PRORROGA",
}


def warmup_ollama() -> bool:
    """
    Pre-carga el modelo en RAM con un prompt corto.
    Retorna True si el modelo respondió correctamente.
    """
    url = f"{OLLAMA_URL}/api/generate"
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": (
            'Extrae datos de este texto médico colombiano. Responde solo JSON.\n'
            'Texto: EPS SURA NIT 800088702 CC - 123456 JUAN PEREZ K800 10/06/2025\n'
            'JSON:'
        ),
        "stream": False,
        "format": "json",
        "options": {"num_predict": 100, "temperature": 0.1},
    }
    try:
        logger.info("Precargando modelo Ollama (%s)...", OLLAMA_MODEL)
        resp = requests.post(url, json=payload, timeout=_TIMEOUT)
        resp.raise_for_status()
        logger.info("Modelo Ollama listo en RAM.")
        return True
    except Exception as e:
        logger.warning("No se pudo precalentar Ollama: %s", e)
        return False


def llamar_ollama(prompt: str) -> Optional[dict]:
    """
    Envía un prompt a Ollama y retorna la respuesta parseada como dict.

    Args:
        prompt: Prompt completo con instrucciones y texto OCR.

    Returns:
        dict con los campos extraídos, o None si falla.
    """
    url = f"{OLLAMA_URL}/api/generate"
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "options": {
            "temperature": 0.1,
            "num_predict": 512,
        },
    }

    try:
        logger.info("Llamando Ollama (%s) en %s", OLLAMA_MODEL, OLLAMA_URL)
        response = requests.post(url, json=payload, timeout=_TIMEOUT)
        response.raise_for_status()

        data = response.json()
        text_response = data.get("response", "")

        logger.info("Ollama respondió (%d chars)", len(text_response))

        result = json.loads(text_response)
        return result

    except requests.ConnectionError:
        logger.warning(
            "No se pudo conectar a Ollama en %s. "
            "El fallback LLM no está disponible.",
            OLLAMA_URL,
        )
        return None

    except requests.Timeout:
        logger.warning("Timeout esperando respuesta de Ollama (%ds)", _TIMEOUT)
        return None

    except requests.HTTPError as e:
        logger.warning("Error HTTP de Ollama: %s", e)
        return None

    except json.JSONDecodeError as e:
        logger.warning("Ollama no retornó JSON válido: %s", e)
        return None

    except Exception as e:
        logger.warning("Error inesperado llamando Ollama: %s", e, exc_info=True)
        return None


def extraer_campos_con_llm(
    texto_ocr: str, campos_faltantes: list[str],
) -> Optional[dict]:
    """
    Usa Ollama LLM para extraer SOLO los campos que regex no pudo.
    Construye un prompt dirigido pidiendo únicamente los campos faltantes.

    Args:
        texto_ocr: Texto crudo del OCR.
        campos_faltantes: Lista de nombres de campos que regex no extrajo.

    Returns:
        dict con los campos extraídos, o None si falla.
    """
    # Construir lista de campos pedidos
    campos_pedidos = {}
    for campo in campos_faltantes:
        if campo in _CAMPO_DESCRIPCIONES:
            campos_pedidos[campo] = _CAMPO_DESCRIPCIONES[campo]

    if not campos_pedidos:
        return None

    campos_str = "\n".join(f'- "{k}": {v}' for k, v in campos_pedidos.items())

    # Limitar texto OCR para no exceder contexto del modelo
    texto_recortado = texto_ocr[:3000]

    prompt = (
        "Eres un extractor de datos de certificados de incapacidad médica colombianos.\n"
        "Del siguiente texto OCR, extrae SOLO estos campos y devuelve JSON puro:\n\n"
        f"{campos_str}\n\n"
        "REGLAS IMPORTANTES:\n"
        "- En Colombia las fechas son DD/MM/YYYY (DÍA/MES/AÑO). "
        "10/06/2025 = 10 de junio 2025, NO 6 de octubre.\n"
        "- Devuelve las fechas en formato YYYY-MM-DD.\n"
        "- Si un campo no se puede extraer, usa null.\n"
        "- Solo devuelve JSON puro, sin explicaciones ni texto adicional.\n"
        "- Los códigos CIE-10 son 1 letra + 2-4 dígitos (ej: K800, O200).\n"
        "- Si ves '0200' donde debería ser un diagnóstico, es 'O200' (la O se confunde con 0).\n\n"
        f"TEXTO OCR:\n{texto_recortado}\n\n"
        "JSON:"
    )

    logger.info(
        "Pidiendo %d campo(s) al LLM: %s",
        len(campos_pedidos), ", ".join(campos_pedidos.keys()),
    )

    result = llamar_ollama(prompt)

    if result:
        logger.info("LLM retornó campos: %s", list(result.keys()))

    return result
