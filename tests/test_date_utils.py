"""
Tests para utilidades de fechas.
"""

import pytest
from app.utils.date_utils import (
    parse_fecha_texto_es,
    parse_fecha_iso,
    normalizar_fecha,
    calcular_fecha_fin,
)


class TestParseFechaTextoES:
    def test_formato_completo(self):
        assert parse_fecha_texto_es("MARTES 10 DE JUNIO DE 2025") == "2025-06-10"

    def test_formato_sin_dia_semana(self):
        assert parse_fecha_texto_es("10 de junio de 2025") == "2025-06-10"

    def test_mes_invalido(self):
        assert parse_fecha_texto_es("10 de inexistente de 2025") is None


class TestParseFechaISO:
    def test_yyyy_mm_dd(self):
        assert parse_fecha_iso("2025-06-10") == "2025-06-10"

    def test_dd_mm_yyyy_slash(self):
        assert parse_fecha_iso("10/06/2025") == "2025-06-10"

    def test_dd_mm_yyyy_dash(self):
        assert parse_fecha_iso("10-06-2025") == "2025-06-10"

    def test_invalido(self):
        assert parse_fecha_iso("no es fecha") is None


class TestNormalizarFecha:
    def test_iso(self):
        assert normalizar_fecha("2025-06-10") == "2025-06-10"

    def test_texto_espanol(self):
        assert normalizar_fecha("10 de junio de 2025") == "2025-06-10"

    def test_slash(self):
        assert normalizar_fecha("10/06/2025") == "2025-06-10"

    def test_vacio(self):
        assert normalizar_fecha("") is None

    def test_none(self):
        assert normalizar_fecha(None) is None


class TestCalcularFechaFin:
    def test_calculo_correcto(self):
        assert calcular_fecha_fin("2025-06-10", 7) == "2025-06-16"

    def test_un_dia(self):
        assert calcular_fecha_fin("2025-06-10", 1) == "2025-06-10"

    def test_cruce_de_mes(self):
        assert calcular_fecha_fin("2025-06-28", 5) == "2025-07-02"
