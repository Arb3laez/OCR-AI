# OCR Incapacidad - Extractor de Certificados Medicos

Sistema backend en Flask + PaddleOCR para extraer informacion estructurada desde certificados de incapacidad medica escaneados (EPS Sura y similares).

Recibe una imagen o PDF, ejecuta OCR, extrae campos con regex, valida consistencia y retorna JSON limpio listo para autollenado de formularios.

## Stack

- **Python 3.10+**
- **Flask** - Framework web
- **PaddleOCR + PaddlePaddle** - Motor OCR
- **OpenCV** - Preprocesamiento de imagen
- **Pydantic v2** - Esquemas y validacion
- **pdf2image** - Conversion PDF a imagen
- **python-dotenv** - Configuracion por entorno

## Instalacion

### 1. Clonar y crear entorno virtual

```bash
git clone <repo-url>
cd PDF_scripy

python -m venv venv

# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

### 2. Instalar PaddlePaddle

PaddlePaddle debe instalarse antes de PaddleOCR. La version depende de tu sistema:

```bash
# CPU (Windows/Linux/Mac)
pip install paddlepaddle

# GPU con CUDA 11.8 (si tienes GPU NVIDIA)
# pip install paddlepaddle-gpu
```

Consulta la guia oficial: https://www.paddlepaddle.org.cn/install/quick

### 3. Instalar dependencias

```bash
pip install -r requirements.txt
```

### 4. Instalar Poppler (solo si vas a procesar PDFs)

pdf2image requiere Poppler instalado en el sistema:

- **Windows**: Descargar desde https://github.com/oschwartz10612/poppler-windows/releases y agregar la carpeta `bin` al PATH del sistema.
- **Linux**: `sudo apt-get install poppler-utils`
- **Mac**: `brew install poppler`

### 5. Configurar entorno

```bash
cp .env.example .env
# Editar .env segun necesidad
```

### 6. Ejecutar

```bash
python run.py
```

El servidor inicia en `http://localhost:5000`.

## Endpoints

### GET /health

Health check del servicio.

```bash
curl http://localhost:5000/health
```

Respuesta:
```json
{"status": "ok", "service": "ocr-incapacidad"}
```

### POST /ocr/incapacidad

Endpoint principal. Recibe imagen/PDF y retorna datos estructurados.

```bash
curl -X POST http://localhost:5000/ocr/incapacidad \
  -F "file=@certificado.jpg"
```

Respuesta exitosa (200):
```json
{
  "success": true,
  "document_type": "certificado_incapacidad",
  "data": {
    "eps": "SURA",
    "nit_eps": "800088702",
    "numero_certificado": "41054115",
    "fecha_generacion": "2025-06-10T10:39:35",
    "afiliado": {
      "tipo_documento": "CC",
      "numero_documento": "1042451817",
      "nombre_completo": "LAURA VANESSA NAVAS CERPA"
    },
    "ips_atiende": "890102768 - IPS CALLE 30 - SOLEDAD",
    "diagnostico_principal": "J0200",
    "diagnostico_relacionado": "Z352",
    "origen": "ENFERMEDAD GENERAL",
    "fecha_inicio": "2025-06-10",
    "duracion_dias": 7,
    "fecha_fin": "2025-06-16",
    "profesional": {
      "tipo_documento": "CC",
      "numero_documento": "22798394",
      "nombre_completo": "YINA MARGARITA BARRIOS ESCORCIA"
    },
    "registro_medico": "8056 - MEDICO ESPECIALISTA"
  },
  "validation": {
    "is_valid": true,
    "errors": [],
    "warnings": []
  },
  "meta": {
    "texto_crudo_ocr": "...",
    "confianza_general": 0.9234,
    "processed_pages": 1
  }
}
```

Error (400):
```json
{
  "success": false,
  "error": "Extensión de archivo no permitida",
  "details": "Extensiones permitidas: png, jpg, jpeg, pdf"
}
```

### POST /ocr/raw

Debug: retorna solo texto OCR crudo.

```bash
curl -X POST http://localhost:5000/ocr/raw \
  -F "file=@certificado.jpg"
```

## Estructura del Proyecto

```
PDF_scripy/
|-- app/
|   |-- __init__.py              # Factory Flask
|   |-- config.py                # Configuracion central
|   |-- routes/
|   |   |-- ocr_routes.py        # Endpoints REST
|   |-- services/
|   |   |-- ocr_service.py       # Motor OCR (PaddleOCR)
|   |   |-- parser_service.py    # Extraccion de campos con regex
|   |   |-- validator_service.py # Validacion de reglas de negocio
|   |   |-- preprocessing_service.py # Preprocesamiento OpenCV
|   |   |-- pdf_service.py       # Conversion PDF a imagen
|   |-- schemas/
|   |   |-- incapacidad_schema.py # Modelos Pydantic
|   |-- utils/
|       |-- file_utils.py        # Manejo de archivos
|       |-- text_utils.py        # Limpieza de texto OCR
|       |-- date_utils.py        # Parsing de fechas
|-- tests/
|   |-- test_text_utils.py
|   |-- test_date_utils.py
|   |-- test_validator.py
|   |-- test_routes.py
|-- uploads/                     # Archivos subidos (temporal)
|-- temp/                        # Archivos temporales PDF
|-- run.py                       # Entry point
|-- requirements.txt
|-- .env.example
|-- README.md
```

## Testing

```bash
# Instalar pytest
pip install pytest

# Ejecutar todos los tests
pytest tests/ -v

# Solo tests unitarios (no requieren PaddleOCR)
pytest tests/test_text_utils.py tests/test_date_utils.py tests/test_validator.py -v
```

### Probar manualmente

```bash
# Con imagen
curl -X POST http://localhost:5000/ocr/incapacidad -F "file=@test.jpg"

# Con PDF
curl -X POST http://localhost:5000/ocr/incapacidad -F "file=@certificado.pdf"

# Solo texto crudo (debug)
curl -X POST http://localhost:5000/ocr/raw -F "file=@test.jpg"

# Sin archivo (debe dar 400)
curl -X POST http://localhost:5000/ocr/incapacidad

# Extension invalida (debe dar 400)
curl -X POST http://localhost:5000/ocr/incapacidad -F "file=@test.exe"
```

### Postman

1. Crear request POST a `http://localhost:5000/ocr/incapacidad`
2. En Body seleccionar `form-data`
3. Agregar key `file` de tipo `File`
4. Seleccionar la imagen o PDF
5. Enviar

## Limitaciones del MVP

- Solo procesa la primera pagina de PDFs multipagina
- Regex disenados para formato EPS Sura; otros formatos pueden necesitar ajustes
- No hay autenticacion ni rate limiting
- No hay cache de resultados OCR
- El preprocesamiento puede no ser optimo para todos los tipos de escaneo
- PaddleOCR en espanol tiene menor precision que en ingles/chino
- Documentos muy rotados, con baja resolucion o con manchas pueden producir texto incompleto
- No detecta automaticamente el tipo de documento

## Mejoras Futuras

- Soporte multipagina completo
- Autenticacion JWT/API key
- Cache Redis para resultados repetidos
- Rate limiting
- Cola de trabajo async (Celery) para procesamiento pesado
- Docker para deployment
- Plantillas de extraccion por tipo de EPS
- Sistema hibrido OCR + LLM para campos ambiguos
- Dashboard de monitoreo de calidad OCR
- Soporte para mas tipos de documentos medicos
