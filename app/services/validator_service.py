"""
Servicio de validación de los 6 campos extraídos.
"""

from __future__ import annotations

import logging
from datetime import date

from app.schemas.incapacidad_schema import IncapacidadData, ValidationResult
from app.utils.text_utils import es_codigo_cie
from app.utils.date_utils import calcular_fecha_fin

logger = logging.getLogger(__name__)


def validar_incapacidad(data: IncapacidadData) -> ValidationResult:
    """
    Valida los 6 campos del formulario.
    Retorna un ValidationResult con errores y advertencias.
    """
    errors: list[str] = []
    warnings: list[str] = []

    # 1. Número de certificado obligatorio
    if not data.numero_certificado:
        errors.append("numero_certificado está vacío o no fue extraído")

    # 2. fecha_inicio debe ser válida
    if data.fecha_inicio:
        if not _es_fecha_valida(data.fecha_inicio):
            errors.append(f"fecha_inicio no tiene formato válido YYYY-MM-DD: '{data.fecha_inicio}'")
    else:
        warnings.append("fecha_inicio no fue extraída")

    # 3. fecha_fin debe ser válida
    if data.fecha_fin:
        if not _es_fecha_valida(data.fecha_fin):
            errors.append(f"fecha_fin no tiene formato válido YYYY-MM-DD: '{data.fecha_fin}'")
    else:
        warnings.append("fecha_fin no fue extraída")

    # 4. duracion_dias debe ser entero positivo
    if data.duracion_dias is not None:
        if data.duracion_dias <= 0:
            errors.append(f"duracion_dias debe ser positivo, se obtuvo: {data.duracion_dias}")
        elif data.duracion_dias > 365:
            warnings.append(f"duracion_dias es inusualmente alto: {data.duracion_dias}")
    else:
        warnings.append("duracion_dias no fue extraída")

    # 5. Consistencia fecha_inicio + duracion_dias = fecha_fin
    if data.fecha_inicio and data.duracion_dias and data.fecha_fin:
        if _es_fecha_valida(data.fecha_inicio) and _es_fecha_valida(data.fecha_fin):
            fecha_fin_calculada = calcular_fecha_fin(data.fecha_inicio, data.duracion_dias)
            if fecha_fin_calculada and fecha_fin_calculada != data.fecha_fin:
                fecha_fin_alt = calcular_fecha_fin(data.fecha_inicio, data.duracion_dias + 1)
                if fecha_fin_alt != data.fecha_fin:
                    warnings.append(
                        f"Inconsistencia en fechas: inicio={data.fecha_inicio}, "
                        f"dias={data.duracion_dias}, fin_extraido={data.fecha_fin}, "
                        f"fin_calculado={fecha_fin_calculada}"
                    )

    # 6. Diagnóstico principal con patrón CIE
    if data.diagnostico_principal:
        if not es_codigo_cie(data.diagnostico_principal):
            warnings.append(
                f"diagnostico_principal no parece código CIE-10: '{data.diagnostico_principal}'"
            )
    else:
        warnings.append("diagnostico_principal no fue extraído")

    # 7. Origen
    if not data.origen:
        warnings.append("origen no fue extraído")

    is_valid = len(errors) == 0

    logger.info(
        "Validación completada: valid=%s, errors=%d, warnings=%d",
        is_valid, len(errors), len(warnings),
    )

    return ValidationResult(
        is_valid=is_valid,
        errors=errors,
        warnings=warnings,
    )


def _es_fecha_valida(fecha_str: str) -> bool:
    """Verifica que un string sea una fecha ISO válida (YYYY-MM-DD)."""
    try:
        date.fromisoformat(fecha_str)
        return True
    except (ValueError, TypeError):
        return False
