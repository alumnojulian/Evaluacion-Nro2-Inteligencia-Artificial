# Sistema TuViaje - IA RAG

## Descripcion

Proyecto academico para la asignatura ISY0101. Implementa una solucion basada en LLM y RAG (Retrieval-Augmented Generation) para la gestion inteligente de informacion en transporte publico.

## Caracteristicas

- Pipeline RAG: ingesta automatica de documentos, segmentacion (chunking) y busqueda semantica con ChromaDB.
- Transparencia: el sistema muestra las fuentes recuperadas en cada respuesta (reporte de conductor vs GPS).
- Seguridad: prompt de sistema robusto para reducir alucinaciones y priorizar reportes de conductores.

## Requisitos

- Python 3.10+
- OpenAI API Key

## Estructura del proyecto

- main.py: pipeline completo (ingesta, chunking, embeddings, Chroma, RetrievalQA).
- data/: carpeta de entrada para archivos de texto (.txt).
- chroma_db/: persistencia local de la base vectorial Chroma.

## Instalacion

1. Clona el repositorio.
2. Instala dependencias:

```bash
pip install -r requirements.txt
```

## Configuracion de API Key

### PowerShell (Windows)

```powershell
$env:OPENAI_API_KEY="tu-clave-aqui"
```

### Bash (Linux/macOS)

```bash
export OPENAI_API_KEY="tu-clave-aqui"
```

## Ejecucion

### Modo interactivo

```bash
python main.py
```

### Consulta directa

```bash
python main.py --question "Que incidentes hay en la linea 101?"
```

## Relacion con la rubrica del informe

- IE4 (Coherencia): el sistema implementa fallback estricto cuando no hay evidencia suficiente.
- IE6 (Arquitectura): componentes alineados a ingesta, vectorstore (Chroma) y orquestacion (RetrievalQA).
- IE9 (Lenguaje tecnico): uso de terminos y practicas de RAG (chunking, embeddings, recuperacion semantica, vectorstore).

## Nota importante

La reflexion individual obligatoria del informe debe ser redactada por cada integrante con lenguaje propio y experiencia real del proceso.
