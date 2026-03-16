"""
Tests para utilidades de texto.
"""

import pytest
from app.utils.text_utils import (
    limpiar_texto_ocr,
    limpiar_numero_documento,
    es_codigo_cie,
    convertir_si_no_a_bool,
    reconstruir_texto_ocr,
    calcular_confianza_promedio,
)


class TestLimpiarTextoOCR:
    def test_multiples_espacios(self):
        assert limpiar_texto_ocr("hola   mundo") == "hola mundo"

    def test_caracteres_control(self):
        assert limpiar_texto_ocr("hola\x00mundo") == "holamundo"

    def test_texto_limpio(self):
        assert limpiar_texto_ocr("texto normal") == "texto normal"


class TestLimpiarNumeroDocumento:
    def test_numero_limpio(self):
        assert limpiar_numero_documento("1042451817") == "1042451817"

    def test_con_puntos(self):
        assert limpiar_numero_documento("1.042.451.817") == "1042451817"

    def test_con_O_por_cero(self):
        assert limpiar_numero_documento("1O42451817") == "1042451817"

    def test_vacio(self):
        assert limpiar_numero_documento("") is None

    def test_none(self):
        assert limpiar_numero_documento(None) is None


class TestEsCodigoCIE:
    def test_codigo_valido(self):
        assert es_codigo_cie("J0200") is True

    def test_codigo_con_punto(self):
        assert es_codigo_cie("M54.5") is True

    def test_codigo_corto(self):
        assert es_codigo_cie("A09") is True

    def test_no_codigo(self):
        assert es_codigo_cie("HOLA") is False

    def test_solo_numeros(self):
        assert es_codigo_cie("12345") is False


class TestConvertirSiNo:
    def test_si(self):
        assert convertir_si_no_a_bool("S") is True
        assert convertir_si_no_a_bool("SI") is True
        assert convertir_si_no_a_bool("SÍ") is True

    def test_no(self):
        assert convertir_si_no_a_bool("N") is False
        assert convertir_si_no_a_bool("NO") is False

    def test_vacio(self):
        assert convertir_si_no_a_bool("") is None

    def test_none(self):
        assert convertir_si_no_a_bool(None) is None


class TestReconstruirTextoOCR:
    def test_vacio(self):
        assert reconstruir_texto_ocr([]) == ""

    def test_resultado_basico(self):
        mock_result = [
            [[[0, 0], [100, 0], [100, 20], [0, 20]], ("Hola", 0.95)],
            [[[110, 0], [200, 0], [200, 20], [110, 20]], ("Mundo", 0.90)],
        ]
        texto = reconstruir_texto_ocr(mock_result)
        assert "Hola" in texto
        assert "Mundo" in texto


class TestConfianzaPromedio:
    def test_calculo_basico(self):
        mock_result = [
            [[[0, 0], [100, 0], [100, 20], [0, 20]], ("texto1", 0.95)],
            [[[0, 30], [100, 30], [100, 50], [0, 50]], ("texto2", 0.85)],
        ]
        conf = calcular_confianza_promedio(mock_result)
        assert conf is not None
        assert 0.89 < conf < 0.91

    def test_sin_datos(self):
        assert calcular_confianza_promedio([]) is None
