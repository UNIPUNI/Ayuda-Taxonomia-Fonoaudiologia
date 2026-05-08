# Pipeline de Analisis de Voz Clinica

Este repositorio contiene una demo funcional para analizar audios clinicos, extraer metricas acusticas, asignar etiquetas heuristicas, guardar sesiones y revisar evolucion longitudinal desde una API FastAPI y un frontend HTML sin build.

## Estado actual

La demo minima ya se puede ejecutar.

Flujos verificados localmente:

- Pipeline directo con `test.wav`
- Endpoint `GET /health`
- Endpoint `POST /analyze`
- Endpoint `GET /patient/{patient_id}`
- Endpoint `GET /patient/{patient_id}/compare`
- Endpoint `GET /sessions`
- Endpoint `POST /batch` con los audios de `integration_audio/`

La verificacion se hizo usando la `.venv` del proyecto y sin depender de `ANTHROPIC_API_KEY`. Cuando la clave no esta configurada, el sistema genera reportes locales de fallback.

## Que incluye

- `api.py`: backend FastAPI
- `frontend/index.html`: interfaz web estatica
- `speech_pipeline/`: extraccion, taxonomia, clustering, feedback y reportes
- `test.wav`: audio simple para una demo rapida
- `integration_audio/`: audios de ejemplo para probar procesamiento por lote
- `outputs/`: salidas JSON y base de sesiones

## Requisitos

Requisitos minimos para la demo:

- Python 3.11 o superior
- Dependencias de `requirements.txt`
- Un navegador para abrir `frontend/index.html`

Setup adicional opcional:

- `ANTHROPIC_API_KEY` si quieres reportes generados por Claude
- Soporte confiable para MP3 en tu entorno si vas a trabajar con `.mp3`
  - La demo verificada usa archivos `.wav`
  - Segun el entorno, `librosa` puede necesitar codecs externos para algunos MP3

## Instalacion

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Clave opcional para Claude

PowerShell:

```powershell
$env:ANTHROPIC_API_KEY="tu_clave"
```

Bash:

```bash
export ANTHROPIC_API_KEY="tu_clave"
```

Si no configuras esa variable, el sistema sigue funcionando con reportes locales de fallback.

## Arranque rapido

### Opcion 1: script de ayuda

Windows:

```bat
run.bat
```

Linux / macOS:

```bash
./run.sh
```

### Opcion 2: comando explicito

Windows:

```powershell
.\.venv\Scripts\python.exe -m uvicorn api:app --reload --host 0.0.0.0 --port 8000
```

Linux / macOS:

```bash
.venv/bin/python -m uvicorn api:app --reload --host 0.0.0.0 --port 8000
```

Cuando la API este levantada, abre `frontend/index.html` en el navegador.

## Demo recomendada

### Demo web

1. Levanta la API en `http://localhost:8000`
2. Abre `frontend/index.html`
3. En "Analizar sesion", sube `test.wav`
4. Usa por ejemplo:
   - paciente: `PDEMO`
   - sesion: `S01`
5. Revisa el resultado, luego consulta el historial del paciente

### Demo por linea de comandos

```powershell
.\.venv\Scripts\python.exe cli.py analyze --audio test.wav --patient PDEMO --session S01
```

### Demo batch

Puedes usar los audios en `integration_audio/`, o armar un `.zip` con nombres del estilo:

- `P001_S01.wav`
- `P001_S02.wav`
- `P002_S01.wav`

El parser toma como `patient_id` y `session_id` los dos ultimos segmentos separados por guion bajo. Por ejemplo, `test_P001_S01.wav` tambien funciona y se interpreta como paciente `P001`, sesion `S01`.

## Limitaciones y pendientes no bloqueantes

No encontre bloqueantes para correr una demo funcional local con WAV. De todos modos, conviene tener en cuenta esto:

- Los reportes de IA avanzada dependen de `ANTHROPIC_API_KEY`
- El soporte MP3 no se verifico en esta revision; el flujo probado fue con WAV
- `outputs/sessions.json` actua como base de datos local simple
- El frontend depende de que la API este disponible en `http://localhost:8000`

## Estructura rapida

```text
.
|-- api.py
|-- cli.py
|-- frontend/
|-- integration_audio/
|-- outputs/
|-- speech_pipeline/
|-- test.wav
|-- requirements.txt
|-- run.bat
`-- run.sh
```

## Modulo interno

Si quieres trabajar solo con el paquete Python del pipeline, revisa `speech_pipeline/README.md`.
