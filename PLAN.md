# Plan de Refactorización: Scanner Inteligente con GPT-4o Vision

## Problema
El parser regex no razona. Confunde fechas, clasifica mal el origen, y captura números fantasma.

## Solución
Crear una clase `ScannerService` que usa GPT-4o Vision como motor de escaneo inteligente.
GPT-4o VE la imagen directamente y RAZONA sobre qué campos existen y cómo extraerlos.

---

## Arquitectura Nueva

```
Imagen/PDF → PDF a imagen (si aplica) → ScannerService (GPT-4o Vision)
                                              │
                                              ├─ Paso 1: VER el documento
                                              ├─ Paso 2: RAZONAR sobre el formato
                                              ├─ Paso 3: EXTRAER campos con contexto
                                              └─ Paso 4: VALIDAR coherencia interna
                                              │
                                              ↓
                                         JSON estructurado
                                              │
                                     (Fallback: PaddleOCR + regex si GPT-4o falla)
```

### vs Arquitectura Actual:
```
ANTES:  Imagen → Preprocessing → PaddleOCR → Texto plano → Regex ciego → JSON (con errores)
AHORA:  Imagen → GPT-4o Vision (ve + razona + extrae) → JSON (inteligente)
```

---

## Cambios por archivo

### 1. NUEVO: `app/services/scanner_service.py` — Clase Scanner Inteligente

**Responsabilidad:** Recibe imagen → envía a GPT-4o Vision con prompt de razonamiento → retorna IncapacidadData validada.

**Prompt con razonamiento (la clave de todo):**

El prompt debe enseñar a GPT-4o a:

a) **Identificar el formato del documento** — diferentes IPS/EPS tienen layouts distintos:
   - EPS Sura: campos en tabla con labels claros
   - Trauma Medical Center: formato corrido con códigos numéricos (6- Accidente)
   - CamScanner: documentos escaneados con ruido
   - Otros formatos desconocidos

b) **Distinguir campos similares** — reglas de razonamiento:
   - "Fecha de Nac" / "FECHA DE NAC" → fecha de NACIMIENTO, NO es fecha de inicio
   - "Fecha" cerca de "Atención" / "Expedición" / "Emisión" → fecha del documento, NO inicio
   - "Inicio" / "Fecha Inicio" / "Fecha inicial" → ESTA es la fecha de inicio
   - NIT (9+ dígitos de empresa) ≠ número de certificado
   - Documento CC ≠ número de certificado
   - Teléfono ≠ número de certificado

c) **Mapear origen con códigos numéricos:**
   - "1-" o "General" o "Común" → ENFERMEDAD GENERAL
   - "2-" o "Laboral" o "Accidente de Trabajo" → ACCIDENTE DE TRABAJO
   - "3-" o "Profesional" → ENFERMEDAD LABORAL
   - "4-" o "Maternidad" → LICENCIA DE MATERNIDAD
   - "5-" o "Paternidad" → LICENCIA DE PATERNIDAD
   - "6-" o "Tránsito" → ACCIDENTE DE TRANSITO

d) **Validar coherencia interna:**
   - fecha_inicio + duracion_dias ≈ fecha_fin (±1 día)
   - Si las fechas no cuadran, revisar si se confundió algún campo
   - duracion_dias debe ser entre 1 y 365 (no 12852)
   - Si no encuentra número de certificado/radicado explícito → null (NO inventar)

e) **Responder con JSON + campo de confianza por campo:**
   ```json
   {
     "origen": {"valor": "ACCIDENTE DE TRANSITO", "confianza": "alta", "fuente": "Campo 'Origen: 6- Accidente de Transito'"},
     "numero_certificado": {"valor": null, "confianza": "alta", "fuente": "No se encontró campo de radicado/certificado en el documento"},
     "fecha_inicio": {"valor": "2026-02-15", "confianza": "alta", "fuente": "Campo 'Inicio: 15/02/2026'"},
     "duracion_dias": {"valor": 30, "confianza": "alta", "fuente": "Campo 'Días: 30'"},
     "fecha_fin": {"valor": "2026-03-16", "confianza": "alta", "fuente": "Campo 'Fin: 16/03/2026'"},
     "diagnostico_principal": {"valor": "S400", "confianza": "alta", "fuente": "Campo 'Diagnostico: S400'"}
   }
   ```

**Estructura de la clase:**
```python
class ScannerService:
    """Escáner inteligente de documentos de incapacidad usando GPT-4o Vision."""

    def __init__(self):
        self.api_key = OPENAI_API_KEY
        self.model = "gpt-4o"
        self.max_tokens = 800  # más tokens para incluir razonamiento
        self.temperature = 0   # determinístico

    def escanear(self, image_path: str) -> Tuple[IncapacidadData, list[str], dict]:
        """
        Escanea un documento de incapacidad.
        Returns: (datos, warnings, metadata con confianza por campo)
        """

    def _build_prompt(self) -> str:
        """Construye el prompt de razonamiento."""

    def _parse_response(self, content: str) -> Tuple[IncapacidadData, list[str], dict]:
        """Parsea la respuesta de GPT-4o con confianza por campo."""

    def _validar_coherencia(self, data: IncapacidadData) -> list[str]:
        """Validación interna: fechas + días cuadran, origen es válido, etc."""
```

### 2. `app/services/ai_extraction_service.py` — SE ELIMINA
Este archivo se reemplaza completamente por `scanner_service.py`.
El prompt actual es demasiado simple (no razona, no distingue campos similares).

### 3. `app/config.py` — Cambios menores
```python
# Scanner GPT-4o Vision (reemplaza AI_EXTRACTION_ENABLED)
SCANNER_ENABLED = os.getenv("SCANNER_ENABLED", "true").lower() == "true"
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o")
SCANNER_MAX_TOKENS = int(os.getenv("SCANNER_MAX_TOKENS", 800))

# PaddleOCR (se mantiene como fallback) — agregar params de detección
OCR_DET_DB_THRESH = float(os.getenv("OCR_DET_DB_THRESH", 0.2))
OCR_DET_DB_BOX_THRESH = float(os.getenv("OCR_DET_DB_BOX_THRESH", 0.4))
OCR_DET_DB_UNCLIP_RATIO = float(os.getenv("OCR_DET_DB_UNCLIP_RATIO", 2.0))
OCR_DET_LIMIT_SIDE_LEN = int(os.getenv("OCR_DET_LIMIT_SIDE_LEN", 1920))
```

### 4. `app/routes/ocr_routes.py` — Flujo simplificado
```python
# Flujo nuevo:
# 1. Scanner GPT-4o Vision (primario) — VE la imagen y RAZONA
# 2. PaddleOCR + regex mejorado (fallback si GPT-4o falla)

if SCANNER_ENABLED and OPENAI_API_KEY:
    try:
        data, warnings, field_confidence = scanner.escanear(image_path)
        texto_crudo = "[Escaneado con GPT-4o Vision]"
        confianza = calcular_confianza_scanner(field_confidence)
    except Exception:
        # Fallback a PaddleOCR + regex
        ...

if data is None:
    ocr_result = ejecutar_ocr(image_path)
    data, warnings = extraer_incapacidad(ocr_result.texto_crudo)
```

### 5. `app/services/ocr_service.py` — Agregar params de detección (fallback)
Mismos cambios del plan anterior: agregar det_db_thresh, det_db_box_thresh,
det_db_unclip_ratio, det_limit_side_len al constructor PaddleOCR.

### 6. `app/services/parser_service.py` — Fixes puntuales al regex (fallback)
Mismos fixes del plan anterior:
- Origen: soportar formato "6- Accidente de Transito"
- Fecha inicio: excluir "Fecha de Nac"
- Nro certificado: excluir CC, NIT, teléfono
Solo se ejecuta si GPT-4o Vision no está disponible.

### 7. `app/schemas/incapacidad_schema.py` — Agregar metadata de confianza
```python
class FieldConfidence(BaseModel):
    """Confianza por campo extraído."""
    valor: Optional[str] = None
    confianza: str = "baja"  # alta, media, baja
    fuente: str = ""  # de dónde se extrajo

class MetaInfo(BaseModel):
    texto_crudo_ocr: str = ""
    confianza_general: Optional[float] = None
    processed_pages: int = 1
    metodo_extraccion: str = "scanner"  # "scanner" o "ocr_regex"
    confianza_campos: Optional[dict] = None  # confianza por campo individual
```

---

## Archivos que NO cambian
- `app/services/validator_service.py`
- `app/services/pdf_service.py`
- `app/services/preprocessing_service.py` (solo se usa en fallback)
- `app/utils/text_utils.py`
- `app/services/llm_service.py` (queda disponible pero no se usa por ahora)

---

## Orden de implementación

| Paso | Archivo | Qué se hace |
|------|---------|-------------|
| 1 | `config.py` | Agregar configs del scanner |
| 2 | `incapacidad_schema.py` | Agregar FieldConfidence y metodo_extraccion |
| 3 | `scanner_service.py` | **NUEVO** — clase scanner con prompt de razonamiento |
| 4 | `ocr_routes.py` | Integrar scanner como método primario |
| 5 | `ocr_service.py` | Tunear params PaddleOCR (fallback) |
| 6 | `parser_service.py` | Fixes puntuales regex (fallback) |
| 7 | Eliminar `ai_extraction_service.py` | Reemplazado por scanner_service |

---

## Resultado esperado con el documento Trauma Medical Center

| Campo | ANTES (regex) | DESPUÉS (Scanner GPT-4o) |
|-------|---------------|--------------------------|
| Origen | ❌ ENFERMEDAD GENERAL | ✅ ACCIDENTE DE TRANSITO |
| Fecha inicio | ❌ 08/01/1991 (nació) | ✅ 2026-02-15 |
| Días | ❌ 12852 | ✅ 30 |
| Fecha fin | ✅ 16/03/2026 | ✅ 2026-03-16 |
| Diagnóstico | ✅ S400 | ✅ S400 |
| Nro certificado | ❌ número fantasma | ✅ null (no existe en doc) |

---

## Costo estimado por documento
- GPT-4o Vision: ~$0.01-0.03 USD por imagen (depende del tamaño)
- Para 1000 documentos/mes: ~$10-30 USD/mes
