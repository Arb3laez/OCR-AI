"""
Tests para los endpoints Flask.
Estos tests usan el cliente de prueba de Flask.
No requieren PaddleOCR instalado para los tests de validación de entrada.
"""

import io
import pytest
from app import create_app


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client


class TestHealthEndpoint:
    def test_health_ok(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.get_json()
        assert data["status"] == "ok"


class TestIncapacidadEndpoint:
    def test_sin_archivo(self, client):
        response = client.post("/ocr/incapacidad")
        assert response.status_code == 400
        data = response.get_json()
        assert data["success"] is False
        assert "archivo" in data["error"].lower() or "file" in data["error"].lower()

    def test_archivo_vacio(self, client):
        data = {"file": (io.BytesIO(b""), "")}
        response = client.post(
            "/ocr/incapacidad",
            data=data,
            content_type="multipart/form-data",
        )
        assert response.status_code == 400

    def test_extension_invalida(self, client):
        data = {"file": (io.BytesIO(b"contenido"), "test.exe")}
        response = client.post(
            "/ocr/incapacidad",
            data=data,
            content_type="multipart/form-data",
        )
        assert response.status_code == 400
        json_data = response.get_json()
        assert "extensi" in json_data["error"].lower() or "permit" in json_data["error"].lower()


class TestRawEndpoint:
    def test_sin_archivo(self, client):
        response = client.post("/ocr/raw")
        assert response.status_code == 400
