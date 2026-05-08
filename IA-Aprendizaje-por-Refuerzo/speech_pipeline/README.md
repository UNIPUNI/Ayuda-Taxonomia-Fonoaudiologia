# Modulo `speech_pipeline`

Este directorio contiene el nucleo del analisis acustico y longitudinal del proyecto.

## Componentes

- `extractor.py`: extrae pitch, HNR, jitter, shimmer, pausas, energia y MFCCs
- `taxonomizador.py`: aplica reglas heuristicas y clustering con HDBSCAN
- `rl_feedback.py`: repondera features a partir de feedback clinico
- `informe.py`: genera reportes con Claude o fallback local
- `comparador.py`: compara sesiones del mismo paciente
- `pipeline.py`: orquesta el flujo completo
- `cli.py`: interfaz de linea de comandos

## Instalacion

Desde la raiz del repositorio:

```bash
pip install -r requirements.txt
```

Si quieres usar Claude para los reportes, configura `ANTHROPIC_API_KEY`. Si no lo haces, el modulo igual funciona con reportes locales de fallback.

## Uso desde Python

```python
from speech_pipeline.pipeline import run_pipeline

result = run_pipeline(
    audio_path="test.wav",
    patient_id="P001",
    session_id="S001",
    feedback_score=4.0,
)

print(result["saved_path"])
print(result["taxonomy"])
print(result["report"][:300])
```

Las salidas se guardan en `outputs/`.

## Uso desde CLI

Analisis de un solo audio:

```bash
python cli.py analyze --audio test.wav --patient P001 --session S01
```

Procesamiento por lote:

```bash
python cli.py batch --folder integration_audio
```

Comparacion longitudinal:

```bash
python cli.py compare --patient P001
```

## Prueba rapida

La forma mas simple de validar el modulo es correr:

```bash
python cli.py analyze --audio test.wav --patient PDEMO --session S01
```

## Nota

Para levantar la API, abrir el frontend y ver una demo completa del sistema, revisa el `README.md` de la raiz del repositorio.
