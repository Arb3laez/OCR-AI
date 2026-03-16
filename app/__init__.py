"""
Factory de la aplicación Flask.
"""

import os
import logging
from flask import Flask
from flask_cors import CORS
from app.config import UPLOAD_FOLDER, TEMP_FOLDER, MAX_CONTENT_LENGTH


def create_app() -> Flask:
    """Crea y configura la instancia de Flask."""
    app = Flask(__name__)
    CORS(app)

    app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH

    # Crear directorios necesarios
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    os.makedirs(TEMP_FOLDER, exist_ok=True)

    # Configurar logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    # Registrar blueprints
    from app.routes.ocr_routes import ocr_bp
    app.register_blueprint(ocr_bp)

    return app
