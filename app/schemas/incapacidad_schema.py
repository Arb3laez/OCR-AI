"""
Esquemas Pydantic para el certificado de incapacidad.
Solo los 6 campos del formulario de registro.
"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field, field_validator


class ValidationResult(BaseModel):
    """Resultado de la validación de datos extraídos."""
    is_valid: bool = True
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class MetaInfo(BaseModel):
    """Metadatos de la extracción."""
    texto_crudo_ocr: str = ""
    confianza_general: Optional[float] = None
    processed_pages: int = 1
    metodo_extraccion: str = "ocr_regex"  # "gpt4o_vision" o "ocr_regex"


class IncapacidadData(BaseModel):
    """Los 6 campos del formulario de registro de incapacidad."""
    # Tipo de incapacidad (General, Accidente de Trabajo, etc.)
    origen: Optional[str] = None
    # Número de radicado
    numero_certificado: Optional[str] = None
    # Fecha inicial (YYYY-MM-DD)
    fecha_inicio: Optional[str] = None
    # Días de incapacidad
    duracion_dias: Optional[int] = None
    # Fecha final (YYYY-MM-DD)
    fecha_fin: Optional[str] = None
    # Diagnóstico CIE-10
    diagnostico_principal: Optional[str] = None

    @field_validator("duracion_dias", mode="before")
    @classmethod
    def parse_duracion(cls, v):
        if v is None:
            return None
        if isinstance(v, str):
            cleaned = "".join(c for c in v if c.isdigit())
            return int(cleaned) if cleaned else None
        return int(v)


class IncapacidadResponse(BaseModel):
    """Respuesta completa del endpoint."""
    success: bool = True
    document_type: str = "certificado_incapacidad"
    data: IncapacidadData = Field(default_factory=IncapacidadData)
    validation: ValidationResult = Field(default_factory=ValidationResult)
    meta: MetaInfo = Field(default_factory=MetaInfo)
