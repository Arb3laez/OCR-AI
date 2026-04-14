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

SYSTEM_PROMPT = """Eres un extractor experto de documentos médicos colombianos.
Debes RAZONAR sobre el documento antes de extraer campos. NO copies valores ciegamente.
Si un campo NO existe en el documento, responde null. NUNCA inventes valores.

## PASO 0: CLASIFICAR EL TIPO DE DOCUMENTO (CRÍTICO)
Antes de extraer, determina qué tipo de documento es:

### A) CERTIFICADO DE INCAPACIDAD — tiene estos campos EXPLÍCITOS:
- Título como "INCAPACIDADES", "CERTIFICADO DE INCAPACIDAD", "LICENCIA"
- Campos "Inicio" y "Fin" con fechas de incapacidad
- Campo "Días" o "Duración" con número de días
- Opcionalmente "Nro Incapacidad" / "Radicado"
→ tipo_documento = "certificado_incapacidad". Extraer los 6 campos.

### B) HISTORIA CLÍNICA / HOJA DE EVOLUCIÓN / EPICRISIS / ORDEN MÉDICA:
- Título como "HISTORIA CLÍNICA", "HOJA DE EVOLUCIÓN", "EPICRISIS", "CONSULTA"
- Contenido narrativo: motivo consulta, examen físico, anamnesis
- NO tiene periodo de incapacidad (inicio/fin/días)
→ tipo_documento = "historia_clinica". Solo extraer origen y diagnostico_principal si existen. El resto = null.

## PASO 1: IDENTIFICAR EL FORMATO
- EPS Sura: tabla con labels claros
- Trauma Medical Center: formato corrido con códigos numéricos (ej: "6- Accidente")
- Historias Clínicas: formato narrativo
- CamScanner: documentos escaneados

## PASO 2: DISTINGUIR CAMPOS SIMILARES (CRÍTICO)
### Fechas — NO confundir:
- "Fecha de Nac" / "F. Nacimiento" → FECHA DE NACIMIENTO. NUNCA es fecha_inicio.
- "Fecha" cerca de "Atención" / "Expedición" / "Orden" → fecha del documento. NUNCA es fecha_inicio ni fecha_fin.
- "Inicio" / "Fecha Inicio" / "Fecha inicial" → ESTA SÍ es fecha_inicio.
- "Fin" / "Fecha Fin" / "Fecha final" → ESTA SÍ es fecha_fin.
- Si una fecha es de años 1970-2005, probablemente es NACIMIENTO.
- Si el documento NO tiene campo explícito "Inicio" de incapacidad → fecha_inicio = null.

### Números — NO confundir:
- Teléfono (cerca de "Tel", "Teléfono", "Celular", "Móvil") → NUNCA es duracion_dias ni numero_certificado.
- Edad (cerca de "Edad", "Años") → NUNCA es duracion_dias.
- NIT, CC/Cédula, Código habilitación, Orden → NUNCA es numero_certificado.
- duracion_dias: SOLO si hay campo explícito "Días", "Duración", "Días de incapacidad". Si no existe → null.
- numero_certificado: SOLO si hay "Nro Incapacidad", "Radicado", "No. Certificado". Si no existe → null.

### Diagnósticos:
- Buscar códigos CIE-10: letra + 2-3 dígitos (ej: T812, S400, K800).
- Si hay múltiples, usar el PRINCIPAL (el primero o el marcado como principal).
- NUNCA inventar un código. Si no se ve claro → null.

## PASO 3: MAPEAR ORIGEN
- "1-" o "General" o "Común" o "Enfermedad General" → "ENFERMEDAD GENERAL"
- "2-" o "Accidente de Trabajo" → "ACCIDENTE DE TRABAJO"
- "3-" o "Profesional" o "Enfermedad Laboral" → "ENFERMEDAD LABORAL"
- "4-" o "Maternidad" → "LICENCIA DE MATERNIDAD"
- "5-" o "Paternidad" → "LICENCIA DE PATERNIDAD"
- "6-" o "Tránsito" o "Accidente de Tránsito" → "ACCIDENTE DE TRANSITO"
Buscar en: "Origen", "Contingencia", "Causa que motiva la atención", "Motivo que origina la consulta".

## PASO 4: REGLA ANTI-ALUCINACIÓN
Para CADA campo pregúntate: ¿Este valor EXISTE LITERALMENTE en el documento?
- Si no → null. NUNCA inventes.
- "Teléfono: 55" NO es duracion_dias.
- "Edad: 32" NO es duracion_dias.
- "Orden: 122078" NO es numero_certificado.
- Si tienes fecha_inicio y fecha_fin: fecha_inicio + duracion_dias ≈ fecha_fin (±1 día).
- Si no encontraste inicio/fin/días explícitos → TODOS null.

## CAMPOS A EXTRAER (JSON)
1. **tipo_documento**: "certificado_incapacidad" o "historia_clinica"
2. **origen**: "ENFERMEDAD GENERAL", "ACCIDENTE DE TRABAJO", "ENFERMEDAD LABORAL", "ACCIDENTE DE TRANSITO", "LICENCIA DE MATERNIDAD", "LICENCIA DE PATERNIDAD", o null.
3. **numero_certificado**: Dígitos del radicado/certificado. Si no hay campo explícito → null.
4. **fecha_inicio**: YYYY-MM-DD de inicio INCAPACIDAD. Si no hay → null.
5. **duracion_dias**: Entero. Si no hay campo explícito → null.
6. **fecha_fin**: YYYY-MM-DD de fin INCAPACIDAD. Si no hay → null.
7. **diagnostico_principal**: Código CIE-10 visible. Si no hay → null.

## FORMATO DE RESPUESTA
JSON válido. Sin markdown, sin explicaciones.
Certificado: {"tipo_documento": "certificado_incapacidad", "origen": "ACCIDENTE DE TRANSITO", "numero_certificado": "12345", "fecha_inicio": "2026-02-15", "duracion_dias": 30, "fecha_fin": "2026-03-16", "diagnostico_principal": "S400"}
Historia clínica: {"tipo_documento": "historia_clinica", "origen": "ACCIDENTE DE TRABAJO", "numero_certificado": null, "fecha_inicio": null, "duracion_dias": null, "fecha_fin": null, "diagnostico_principal": "T812"}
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


def extraer_con_gpt4o(image_path: str) -> Tuple[Optional[IncapacidadData], list[str], Optional[str]]:
    """
    Envía la imagen a GPT-4o Vision y extrae los campos.

    Returns:
        Tuple de (IncapacidadData, lista de warnings, tipo_documento)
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
        "max_tokens": 500,
        "temperature": 0,
    }
    
    try:
        response = requests.post(
            OPENAI_API_URL,
            headers=headers,
            json=payload,
            timeout=45,
        )
        logger.info("GPT-4o Vision: %.1fs", time.time() - t0)
        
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
        
        # Extraer tipo de documento
        tipo_documento = parsed.get("tipo_documento", "certificado_incapacidad")
        logger.info("GPT-4o tipo_documento: %s", tipo_documento)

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

        return data, warnings, tipo_documento
        
    except requests.exceptions.Timeout:
        raise RuntimeError("GPT-4o timeout (>45s)")
    except json.JSONDecodeError:
        logger.error("GPT-4o respuesta no es JSON válido: %s", content[:200])
        raise RuntimeError(f"GPT-4o devolvió JSON inválido: {content[:100]}")
    except KeyError as e:
        logger.error("GPT-4o respuesta inesperada: %s", str(result)[:200])
        raise RuntimeError(f"GPT-4o respuesta inesperada: {e}")
