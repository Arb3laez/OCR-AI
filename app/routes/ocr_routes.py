"""
Rutas Flask para el servicio OCR.
Endpoints para procesamiento de documentos de incapacidad.
"""

from __future__ import annotations

import time
import logging
from flask import Blueprint, request, jsonify, send_from_directory

import fitz  # PyMuPDF — extracción de texto ultrarrápida sin OCR

from app.config import AUTO_CLEANUP, AI_EXTRACTION_ENABLED, OPENAI_API_KEY
from app.utils.file_utils import allowed_file, save_upload, cleanup_files
from app.services.ocr_service import ejecutar_ocr
from app.services.parser_service import extraer_incapacidad
from app.services.validator_service import validar_incapacidad
from app.services.pdf_service import pdf_to_images
from app.services.ai_extraction_service import extraer_con_gpt4o
from app.services.preprocessing_service import corregir_rotacion_si_necesario
from app.schemas.incapacidad_schema import IncapacidadResponse, MetaInfo


# Keywords para clasificación rápida de documentos
_KW_CERTIFICADO = [
    "INCAPACIDAD", "CERTIFICADO", "LICENCIA NRO",
    "FECHA INICIO", "FECHA FIN", "DURACIÓN", "DURACION",
    "DIAS DE INCAPACIDAD", "NRO INCAPACIDAD", "RADICADO",
]
_KW_HISTORIA = [
    "HISTORIA CLINICA", "HISTORIA CLÍNICA", "HOJA DE EVOLUCION",
    "HOJA DE EVOLUCIÓN", "EPICRISIS", "ANAMNESIS", "EXAMEN FISICO",
    "EXAMEN FÍSICO", "SIGNOS VITALES",
]

_RECHAZO_JSON = {
    "success": False,
    "error": "El documento no corresponde a un certificado de incapacidad",
    "document_type": "historia_clinica",
    "details": "Se detectó una historia clínica, orden médica u otro documento "
               "sin datos de incapacidad (inicio, fin, días). "
               "Por favor suba un certificado de incapacidad válido.",
}


def _prefiltro_pdf_rapido(filepath: str) -> bool:
    """
    Extrae texto del PDF con PyMuPDF (sin OCR, instantáneo).
    Retorna True si el documento debe ser RECHAZADO (es historia clínica).
    Para PDFs escaneados sin texto embebido, retorna False (no puede decidir).
    """
    try:
        t0 = time.time()
        doc = fitz.open(filepath)
        texto = ""
        for page in doc:
            texto += page.get_text()
        doc.close()
        texto_upper = texto.upper()
        elapsed = time.time() - t0

        if not texto_upper.strip():
            logger.info(" Pre-filtro PDF: %.3fs (sin texto embebido, pasa a GPT-4o)", elapsed)
            return False  # PDF escaneado, no puede decidir

        tiene_certificado = any(kw in texto_upper for kw in _KW_CERTIFICADO)
        tiene_historia = any(kw in texto_upper for kw in _KW_HISTORIA)

        if tiene_historia and not tiene_certificado:
            logger.info(" Pre-filtro PDF rechazó en %.3fs (historia clínica)", elapsed)
            return True

        logger.info(" Pre-filtro PDF: %.3fs (certificado válido, pasa a extracción)", elapsed)
        return False
    except Exception as e:
        logger.warning("Pre-filtro PDF falló: %s (continuando)", e)
        return False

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

        # --- Pre-filtro ultrarrápido para PDFs (PyMuPDF, sin OCR) ---
        if ext == "pdf" and _prefiltro_pdf_rapido(filepath):
            return jsonify(_RECHAZO_JSON), 422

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

        # --- Corrección de rotación 90° (fotos de documentos de lado) ---
        corregir_rotacion_si_necesario(image_path)

        # ============================================================
        # Método AI (GPT-4o Vision) — primario si está habilitado
        # ============================================================
        use_ai = AI_EXTRACTION_ENABLED and OPENAI_API_KEY
        ai_used = False
        data = None
        parser_warnings = []
        texto_crudo_ocr = ""
        confianza = 0.0
        metodo_extraccion = "ocr_regex"
        tipo_documento_ai = None

        if use_ai:
            try:
                t0 = time.time()
                data, parser_warnings, tipo_documento_ai = extraer_con_gpt4o(image_path)
                ai_time = time.time() - t0
                logger.info(" GPT-4o Vision: %.1fs (tipo=%s)", ai_time, tipo_documento_ai)
                ai_used = True
                metodo_extraccion = "gpt4o_vision"
                texto_crudo_ocr = "[Extraído con GPT-4o Vision]"
                confianza = 0.98
            except Exception as e:
                logger.warning("GPT-4o falló, usando fallback OCR+regex: %s", str(e))
                parser_warnings.append(f"AI falló ({e}), se usó OCR+regex como fallback")

        # ============================================================
        # Fallback: PaddleOCR + regex (sol  o si GPT-4o no disponible/falló)
        # ============================================================
        if data is None:
            try:
                t0 = time.time()
                ocr_result = ejecutar_ocr(image_path)
                logger.info(" PaddleOCR: %.1fs", time.time() - t0)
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

            # --- Pre-filtro por keywords (solo en fallback OCR) ---
            texto_upper = ocr_result.texto_crudo.upper()
            keywords_certificado = [
                "INCAPACIDAD", "CERTIFICADO", "LICENCIA NRO",
                "FECHA INICIO", "FECHA FIN", "DURACIÓN", "DURACION",
                "DIAS DE INCAPACIDAD", "NRO INCAPACIDAD", "RADICADO",
            ]
            keywords_historia = [
                "HISTORIA CLINICA", "HISTORIA CLÍNICA", "HOJA DE EVOLUCION",
                "HOJA DE EVOLUCIÓN", "EPICRISIS", "ANAMNESIS", "EXAMEN FISICO",
                "EXAMEN FÍSICO", "SIGNOS VITALES",
            ]
            tiene_kw_certificado = any(kw in texto_upper for kw in keywords_certificado)
            tiene_kw_historia = any(kw in texto_upper for kw in keywords_historia)

            if tiene_kw_historia and not tiene_kw_certificado:
                logger.info("Pre-filtro OCR rechazó documento (historia clínica)")
                return jsonify({
                    "success": False,
                    "error": "El documento no corresponde a un certificado de incapacidad",
                    "document_type": "historia_clinica",
                    "details": "Se detectó una historia clínica, orden médica u otro documento sin datos de incapacidad.",
                }), 422

            t0 = time.time()
            data, regex_warnings = extraer_incapacidad(ocr_result.texto_crudo)
            parser_warnings.extend(regex_warnings)
            logger.info(" Parser regex: %.3fs", time.time() - t0)
            texto_crudo_ocr = ocr_result.texto_crudo
            confianza = ocr_result.confianza

        # --- Validar tipo de documento ---
        # GPT-4o clasificó como historia clínica
        es_historia_clinica = tipo_documento_ai == "historia_clinica"

        # Respaldo: si los 3 campos clave son null → no es certificado
        campos_incapacidad_vacios = (
            data.fecha_inicio is None
            and data.fecha_fin is None
            and data.duracion_dias is None
            
        )

        if es_historia_clinica or campos_incapacidad_vacios:
            tipo_detectado = tipo_documento_ai or "documento_sin_incapacidad"
            logger.info("Documento rechazado: tipo=%s, campos_vacios=%s", tipo_detectado, campos_incapacidad_vacios)
            return jsonify({
                "success": False,
                "error": "El documento no corresponde a un certificado de incapacidad", 
                "document_type": tipo_detectado,
                "details": "Se detectó una historia clínica, orden médica u otro documento sin datos de incapacidad (inicio, fin, días). Por favor suba un certificado de incapacidad válido.",
            }), 422    


        if es_historia_clinica or campos_incapacidad_vacios:
            tipo_detectado = tipo_documento_ai or "documento_sin_incapacidad"
            logger.info("Documento rechazado: tipo=%s, campos_vacios=%s", tipo_detectado, campos_incapacidad_vacios)
            return jsonify({
                "success": False,
                "error": "El documento no corresponde a un certificado de incapacidad",
                "document_type": tipo_detectado,
                "details": "Se detectó una historia clínica, orden médica u otro documento sin datos de incapacidad",
            }), 422

        # --- Validar campos ---
        validation = validar_incapacidad(data)
        logger.info(" TOTAL: %.1fs (AI=%s)", time.time() - t_total, ai_used)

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
                metodo_extraccion=metodo_extraccion,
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
