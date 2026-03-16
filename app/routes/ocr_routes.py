"""
Rutas Flask para el servicio OCR.
Endpoints para procesamiento de documentos de incapacidad.
"""

from __future__ import annotations

import time
import logging
from flask import Blueprint, request, jsonify, send_from_directory

from app.config import AUTO_CLEANUP, AI_EXTRACTION_ENABLED, OPENAI_API_KEY
from app.utils.file_utils import allowed_file, save_upload, cleanup_files
from app.services.ocr_service import ejecutar_ocr
from app.services.parser_service import extraer_incapacidad
from app.services.validator_service import validar_incapacidad
from app.services.pdf_service import pdf_to_images
from app.services.ai_extraction_service import extraer_con_gpt4o
from app.schemas.incapacidad_schema import IncapacidadResponse, MetaInfo

logger = logging.getLogger(__name__)

ocr_bp = Blueprint("ocr", __name__)


@ocr_bp.route("/", methods=["GET"])
def test_page():
    """Página de prueba para subir archivos."""
    from app.config import BASE_DIR
    return send_from_directory(str(BASE_DIR), "test_upload.html")


@ocr_bp.route("/health", methods=["GET"])
def health():
    """Endpoint de health check."""
    return jsonify({"status": "ok", "service": "ocr-incapacidad"}), 200


@ocr_bp.route("/ocr/incapacidad", methods=["POST"])
def procesar_incapacidad():
    """
    Endpoint principal: recibe imagen/PDF de certificado de incapacidad,
    ejecuta OCR, extrae campos y retorna JSON estructurado.

    Espera multipart/form-data con campo 'file'.

    Códigos de respuesta:
    - 200: Procesamiento exitoso
    - 400: Archivo faltante o extensión inválida
    - 422: OCR exitoso pero datos críticos no validaron
    - 500: Error interno
    """
    files_to_cleanup: list[str] = []

    try:
        # --- Validación del archivo ---
        if "file" not in request.files:
            return jsonify({
                "success": False,
                "error": "No se envió archivo",
                "details": "Se espera un campo 'file' en multipart/form-data",
            }), 400

        file = request.files["file"]

        if file.filename == "" or file.filename is None:
            return jsonify({
                "success": False,
                "error": "Archivo vacío",
                "details": "El nombre del archivo está vacío",
            }), 400

        if not allowed_file(file.filename):
            return jsonify({
                "success": False,
                "error": "Extensión de archivo no permitida",
                "details": "Extensiones permitidas: png, jpg, jpeg, pdf",
            }), 400

        # --- Guardar archivo ---
        t_total = time.time()
        filepath, ext = save_upload(file)
        files_to_cleanup.append(filepath)

        # --- Si es PDF, convertir a imagen ---
        image_path = filepath
        processed_pages = 1

        if ext == "pdf":
            try:
                t0 = time.time()
                image_paths = pdf_to_images(filepath, max_pages=1)
                logger.info("⏱ PDF→imagen: %.1fs", time.time() - t0)
                if not image_paths:
                    return jsonify({
                        "success": False,
                        "error": "No se pudieron extraer páginas del PDF",
                    }), 400
                image_path = image_paths[0]
                files_to_cleanup.extend(image_paths)
                processed_pages = len(image_paths)
            except ImportError as e:
                return jsonify({
                    "success": False,
                    "error": "Dependencia faltante para procesar PDF",
                    "details": str(e),
                }), 500
            except RuntimeError as e:
                return jsonify({
                    "success": False,
                    "error": "Error procesando PDF",
                    "details": str(e),
                }), 400

        # ============================================================
        # Método AI (GPT-4o Vision) — primario si está habilitado
        # ============================================================
        use_ai = AI_EXTRACTION_ENABLED and OPENAI_API_KEY
        ai_used = False
        data = None
        parser_warnings = []
        texto_crudo_ocr = ""
        confianza = 0.0

        if use_ai:
            try:
                t0 = time.time()
                data, parser_warnings = extraer_con_gpt4o(image_path)
                ai_time = time.time() - t0
                logger.info("⏱ GPT-4o Vision: %.1fs", ai_time)
                ai_used = True
                texto_crudo_ocr = "[Extraído con GPT-4o Vision]"
                confianza = 0.98
            except Exception as e:
                logger.warning("GPT-4o falló, usando fallback OCR+regex: %s", str(e))
                parser_warnings.append(f"AI falló ({e}), se usó OCR+regex como fallback")

        # ============================================================
        # Fallback: PaddleOCR + regex
        # ============================================================
        if data is None:
            try:
                t0 = time.time()
                ocr_result = ejecutar_ocr(image_path)
                logger.info("⏱ PaddleOCR: %.1fs", time.time() - t0)
            except RuntimeError as e:
                return jsonify({
                    "success": False,
                    "error": "Error en el motor OCR",
                    "details": str(e),
                }), 500

            if not ocr_result.texto_crudo:
                return jsonify({
                    "success": False,
                    "error": "OCR no detectó texto en el documento",
                    "details": "La imagen puede estar vacía, borrosa o no contener texto legible",
                }), 422

            t0 = time.time()
            data, regex_warnings = extraer_incapacidad(ocr_result.texto_crudo)
            parser_warnings.extend(regex_warnings)
            logger.info("⏱ Parser regex: %.3fs", time.time() - t0)
            texto_crudo_ocr = ocr_result.texto_crudo
            confianza = ocr_result.confianza

        # --- Validar ---
        validation = validar_incapacidad(data)
        logger.info("⏱ TOTAL: %.1fs (AI=%s)", time.time() - t_total, ai_used)

        # Combinar warnings del parser y validación
        all_warnings = parser_warnings + validation.warnings
        validation.warnings = all_warnings

        # --- Construir respuesta ---
        response = IncapacidadResponse(
            success=True,
            document_type="certificado_incapacidad",
            data=data,
            validation=validation,
            meta=MetaInfo(
                texto_crudo_ocr=texto_crudo_ocr,
                confianza_general=confianza,
                processed_pages=processed_pages,
            ),
        )

        # Decidir código HTTP
        status_code = 200 if validation.is_valid else 422

        return jsonify(response.model_dump()), status_code

    except Exception as e:
        logger.error("Error interno procesando incapacidad: %s", str(e), exc_info=True)
        return jsonify({
            "success": False,
            "error": "Error interno del servidor",
            "details": str(e),
        }), 500

    finally:
        if AUTO_CLEANUP:
            cleanup_files(files_to_cleanup)


@ocr_bp.route("/ocr/raw", methods=["POST"])
def ocr_raw():
    """
    Endpoint de debug: devuelve solo el texto OCR crudo y la confianza.
    Útil para inspeccionar qué lee PaddleOCR antes de aplicar parsing.
    """
    files_to_cleanup: list[str] = []

    try:
        if "file" not in request.files:
            return jsonify({"success": False, "error": "No se envió archivo"}), 400

        file = request.files["file"]

        if file.filename == "" or file.filename is None:
            return jsonify({"success": False, "error": "Archivo vacío"}), 400

        if not allowed_file(file.filename):
            return jsonify({"success": False, "error": "Extensión no permitida"}), 400

        filepath, ext = save_upload(file)
        files_to_cleanup.append(filepath)

        image_path = filepath
        if ext == "pdf":
            image_paths = pdf_to_images(filepath, max_pages=1)
            if not image_paths:
                return jsonify({"success": False, "error": "No se pudo procesar el PDF"}), 400
            image_path = image_paths[0]
            files_to_cleanup.extend(image_paths)

        ocr_result = ejecutar_ocr(image_path)

        return jsonify({
            "success": True,
            "texto_crudo": ocr_result.texto_crudo,
            "confianza_general": ocr_result.confianza,
            "num_detections": len(ocr_result.raw_result),
        }), 200

    except Exception as e:
        logger.error("Error en OCR raw: %s", str(e), exc_info=True)
        return jsonify({"success": False, "error": str(e)}), 500

    finally:
        if AUTO_CLEANUP:
            cleanup_files(files_to_cleanup)
