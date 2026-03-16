"""
Servicio de extracción de campos usando GPT-4o Vision.
Envía la imagen del certificado de incapacidad directamente a GPT-4o
y recibe los 6 campos estructurados en JSON.
"""

import base64
import json
import logging
import time
from pathlib import Path
from typing import Optional, Tuple

import requests

from app.config import OPENAI_API_KEY
from app.schemas.incapacidad_schema import IncapacidadData

logger = logging.getLogger(__name__)

OPENAI_API_URL = "https://api.openai.com/v1/chat/completions"

SYSTEM_PROMPT = """Eres un extractor de datos de certificados de incapacidad médica colombianos.
Tu tarea es analizar la imagen del documento y extraer EXACTAMENTE estos 6 campos:

1. **origen**: Tipo de contingencia/origen de la incapacidad. Valores posibles:
   - "ENFERMEDAD GENERAL" (también si dice "Común", "General", "Enfermedad Común")
   - "ACCIDENTE DE TRABAJO" (también si dice "Laboral")
   - "ENFERMEDAD LABORAL" (también si dice "Profesional")
   - "ACCIDENTE DE TRANSITO"
   - "LICENCIA DE MATERNIDAD" (también si dice "Maternidad", "Licencia Maternidad")
   - "LICENCIA DE PATERNIDAD" (también si dice "Paternidad")

2. **numero_certificado**: Número de radicado, licencia, certificado, incapacidad o autorización.
   Solo dígitos numéricos. Busca campos como "No. Licencia", "Nro Incapacidad", "No. Autorización", "Nro. Certificado".

3. **fecha_inicio**: Fecha de inicio de la incapacidad en formato YYYY-MM-DD.
   Busca "Fecha Inicio", "Fecha De Inicio", "Fecha inicial".

4. **duracion_dias**: Número entero de días de incapacidad.
   Busca "Días Solicitados", "Días de Incapacidad", "Total días", "Duración".

5. **fecha_fin**: Fecha de fin de la incapacidad en formato YYYY-MM-DD.
   Busca "Fecha Fin", "Fecha De Terminación", "Fecha final", "Fecha de fin".

6. **diagnostico_principal**: Código CIE-10 del diagnóstico principal (ej: O829, H159, K800, B34).
   Busca "Diagnóstico Principal", "Código de diagnóstico principal", "Diagnóstico", "Dx".
   Solo el CÓDIGO, no la descripción.

REGLAS:
- Responde SOLO con un JSON válido, sin texto adicional, sin markdown, sin explicaciones.
- Si un campo no está visible o no existe en el documento, usa null.
- Las fechas SIEMPRE en formato YYYY-MM-DD.
- El origen SIEMPRE debe ser uno de los valores exactos listados arriba.
- duracion_dias debe ser un número entero, no un string.
- numero_certificado debe ser un string de solo dígitos.
- diagnostico_principal debe ser solo el código CIE-10 (letras+números), sin la descripción.

Ejemplo de respuesta:
{"origen": "ENFERMEDAD GENERAL", "numero_certificado": "374451", "fecha_inicio": "2026-01-20", "duracion_dias": 126, "fecha_fin": "2026-05-25", "diagnostico_principal": "O829"}
"""


def _encode_image_base64(image_path: str) -> str:
    """Lee una imagen y la convierte a base64."""
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def _get_mime_type(image_path: str) -> str:
    """Determina el MIME type de la imagen."""
    ext = Path(image_path).suffix.lower()
    mime_map = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".gif": "image/gif",
        ".webp": "image/webp",
    }
    return mime_map.get(ext, "image/png")


def extraer_con_gpt4o(image_path: str) -> Tuple[Optional[IncapacidadData], list[str]]:
    """
    Envía la imagen a GPT-4o Vision y extrae los 6 campos.
    
    Returns:
        Tuple de (IncapacidadData, lista de warnings)
    """
    warnings = []
    
    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY no está configurada en .env")
    
    # Codificar imagen
    t0 = time.time()
    img_base64 = _encode_image_base64(image_path)
    mime_type = _get_mime_type(image_path)
    logger.info("⏱ Codificar imagen: %.2fs", time.time() - t0)
    
    # Llamar a GPT-4o
    t0 = time.time()
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {OPENAI_API_KEY}",
    }
    
    payload = {
        "model": "gpt-4o",
        "messages": [
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Extrae los 6 campos de este certificado de incapacidad. Responde SOLO con JSON.",
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{mime_type};base64,{img_base64}",
                            "detail": "high",
                        },
                    },
                ],
            },
        ],
        "max_tokens": 300,
        "temperature": 0,
    }
    
    try:
        response = requests.post(
            OPENAI_API_URL,
            headers=headers,
            json=payload,
            timeout=45,
        )
        logger.info("⏱ GPT-4o Vision: %.1fs", time.time() - t0)
        
        if response.status_code != 200:
            error_detail = response.text[:500]
            logger.error("GPT-4o error %d: %s", response.status_code, error_detail)
            raise RuntimeError(f"GPT-4o API error {response.status_code}: {error_detail}")
        
        result = response.json()
        content = result["choices"][0]["message"]["content"].strip()
        
        # Limpiar posible markdown wrapping
        if content.startswith("```"):
            content = content.split("\n", 1)[-1]
            if content.endswith("```"):
                content = content[:-3]
            content = content.strip()
        
        logger.info("GPT-4o respuesta: %s", content[:200])
        
        # Parsear JSON
        parsed = json.loads(content)
        
        # Construir IncapacidadData
        data = IncapacidadData(
            origen=parsed.get("origen"),
            numero_certificado=parsed.get("numero_certificado"),
            fecha_inicio=parsed.get("fecha_inicio"),
            duracion_dias=parsed.get("duracion_dias"),
            fecha_fin=parsed.get("fecha_fin"),
            diagnostico_principal=parsed.get("diagnostico_principal"),
        )
        
        # Generar warnings para campos faltantes
        for campo in ["origen", "numero_certificado", "fecha_inicio", "duracion_dias", "fecha_fin", "diagnostico_principal"]:
            if getattr(data, campo) is None:
                warnings.append(f"No se pudo extraer {campo}")
        
        return data, warnings
        
    except requests.exceptions.Timeout:
        raise RuntimeError("GPT-4o timeout (>45s)")
    except json.JSONDecodeError as e:
        logger.error("GPT-4o respuesta no es JSON válido: %s", content[:200])
        raise RuntimeError(f"GPT-4o devolvió JSON inválido: {e}")
    except KeyError as e:
        logger.error("GPT-4o respuesta inesperada: %s", str(result)[:200])
        raise RuntimeError(f"GPT-4o respuesta inesperada: {e}")
