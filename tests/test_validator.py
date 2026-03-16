"""
Tests para el servicio de validación.
"""

import pytest
from app.schemas.incapacidad_schema import IncapacidadData, AfiliadoSchema, ProfesionalSchema
from app.services.validator_service import validar_incapacidad


def _make_data(**overrides) -> IncapacidadData:
    """Helper para crear datos de prueba con valores por defecto."""
    defaults = {
        "numero_certificado": "41054115",
        "eps": "SURA",
        "fecha_inicio": "2025-06-10",
        "fecha_fin": "2025-06-16",
        "duracion_dias": 7,
        "diagnostico_principal": "J0200",
        "origen": "ENFERMEDAD GENERAL",
        "afiliado": AfiliadoSchema(
            tipo_documento="CC",
            numero_documento="1042451817",
            nombre_completo="LAURA VANESSA NAVAS CERPA",
        ),
        "profesional": ProfesionalSchema(
            tipo_documento="CC",
            numero_documento="22798394",
            nombre_completo="YINA MARGARITA BARRIOS ESCORCIA",
        ),
    }
    defaults.update(overrides)
    return IncapacidadData(**defaults)


class TestValidarIncapacidad:
    def test_datos_completos_validos(self):
        data = _make_data()
        result = validar_incapacidad(data)
        assert result.is_valid is True
        assert len(result.errors) == 0

    def test_sin_numero_certificado(self):
        data = _make_data(numero_certificado=None)
        result = validar_incapacidad(data)
        assert result.is_valid is False
        assert any("numero_certificado" in e for e in result.errors)

    def test_sin_documento_afiliado(self):
        data = _make_data(
            afiliado=AfiliadoSchema(nombre_completo="TEST")
        )
        result = validar_incapacidad(data)
        assert result.is_valid is False

    def test_fecha_inconsistente(self):
        data = _make_data(
            fecha_inicio="2025-06-10",
            duracion_dias=7,
            fecha_fin="2025-06-20",  # Debería ser 16
        )
        result = validar_incapacidad(data)
        assert any("Inconsistencia" in w for w in result.warnings)

    def test_diagnostico_no_cie(self):
        data = _make_data(diagnostico_principal="HOLA")
        result = validar_incapacidad(data)
        assert any("CIE" in w for w in result.warnings)

    def test_duracion_negativa(self):
        data = _make_data(duracion_dias=-3)
        result = validar_incapacidad(data)
        assert any("positivo" in e for e in result.errors)
