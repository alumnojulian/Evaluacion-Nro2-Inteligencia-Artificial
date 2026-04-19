import argparse
import os
from pathlib import Path
from typing import List

from langchain.prompts import PromptTemplate
from langchain_community.document_loaders import TextLoader

try:
    # Compatible with modern split package
    from langchain_text_splitters import CharacterTextSplitter
except ImportError:
    from langchain.text_splitter import CharacterTextSplitter

try:
    # Preferred package in recent LangChain versions
    from langchain_chroma import Chroma
except ImportError:
    from langchain_community.vectorstores import Chroma

from langchain.chains import RetrievalQA
from langchain_openai import ChatOpenAI, OpenAIEmbeddings


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
CHROMA_DIR = PROJECT_DIR / "chroma_db"

FALLBACK_ANSWER = "No dispongo de datos actualizados para esa consulta"


SYSTEM_PROMPT = """
Eres un asistente de transporte publico del proyecto academico 'Tu Viaje'.
Responde UNICAMENTE con base en el contexto recuperado.

Reglas obligatorias:
1) Prioriza los 'Reportes de Conductores' por encima de datos GPS cuando haya conflicto.
2) Si la evidencia del contexto es insuficiente, ambigua o no responde la pregunta, responde exactamente:
   No dispongo de datos actualizados para esa consulta
3) No inventes rutas, horarios, incidentes ni estados de servicio.
4) Responde de forma breve y clara en espanol.

Contexto:
{context}

Pregunta:
{question}

Respuesta:
""".strip()


def ensure_sample_data(data_dir: Path) -> None:
    """Create minimal sample files so the pipeline can run out-of-the-box."""
    data_dir.mkdir(parents=True, exist_ok=True)

    samples = {
        "gps_linea_101.txt": (
            "GPS Linea 101 - 2026-04-19 08:10\n"
            "Unidad BUS-101 con retraso de 5 minutos cerca de Av. Central.\n"
            "Velocidad promedio 18 km/h por congestion.\n"
        ),
        "gps_linea_203.txt": (
            "GPS Linea 203 - 2026-04-19 08:15\n"
            "Unidad BUS-203 en servicio regular con ocupacion media.\n"
            "Sin desvio reportado en los ultimos 20 minutos.\n"
        ),
        "reporte_conductor_101.txt": (
            "Reporte de Conductor - Linea 101 - 2026-04-19 08:12\n"
            "Se reporta cierre temporal por accidente en Av. Central y Calle 8.\n"
            "Desvio activo por Ruta Alterna Norte. Retraso estimado: 20 minutos.\n"
            "Se recomienda informar a pasajeros en paradas principales.\n"
        ),
        "reporte_conductor_203.txt": (
            "Reporte de Conductor - Linea 203 - 2026-04-19 08:18\n"
            "Se detecta alta demanda en terminal sur.\n"
            "Se solicita refuerzo de unidad en hora pico.\n"
        ),
    }

    for filename, content in samples.items():
        file_path = data_dir / filename
        if not file_path.exists():
            file_path.write_text(content, encoding="utf-8")


def infer_doc_type(path: Path) -> str:
    name = path.name.lower()
    if "reporte" in name or "conductor" in name:
        return "reporte_conductor"
    if "gps" in name:
        return "gps"
    return "otro"


def load_documents(data_dir: Path):
    txt_files = sorted(data_dir.glob("*.txt"))
    if not txt_files:
        raise FileNotFoundError(
            f"No se encontraron archivos .txt en: {data_dir}. "
            "Agrega datos en la carpeta data/ e intenta nuevamente."
        )

    documents = []
    for file_path in txt_files:
        loader = TextLoader(str(file_path), encoding="utf-8")
        docs = loader.load()
        doc_type = infer_doc_type(file_path)
        for d in docs:
            d.metadata["source"] = file_path.name
            d.metadata["doc_type"] = doc_type
        documents.extend(docs)

    return documents


def split_documents(documents):
    splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    return splitter.split_documents(documents)


def build_vector_store(chunks, persist_dir: Path):
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(persist_dir),
        collection_name="tu_viaje_docs",
    )
    return vector_store


def build_qa_chain(vector_store):
    prompt = PromptTemplate(
        template=SYSTEM_PROMPT,
        input_variables=["context", "question"],
    )

    llm = ChatOpenAI(model="gpt-4o", temperature=0)
    retriever = vector_store.as_retriever(
        search_type="similarity_score_threshold",
        search_kwargs={"k": 8, "score_threshold": 0.35},
    )

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": prompt},
    )
    return qa_chain


def ask_question(qa_chain, question: str) -> None:
    result = qa_chain.invoke({"query": question})
    answer = (result.get("result") or "").strip()
    source_docs = result.get("source_documents", [])

    if not answer:
        answer = FALLBACK_ANSWER

    # Safety net to enforce the required fallback when no context was retrieved.
    if not source_docs and answer != FALLBACK_ANSWER:
        answer = FALLBACK_ANSWER

    print("\nRespuesta:")
    print(answer)

    if source_docs:
        print("\nFuentes recuperadas:")
        seen: List[str] = []
        for doc in source_docs:
            source = doc.metadata.get("source", "desconocida")
            doc_type = doc.metadata.get("doc_type", "otro")
            line = f"- {source} ({doc_type})"
            if line not in seen:
                print(line)
                seen.append(line)


def main() -> None:
    parser = argparse.ArgumentParser(description="Pipeline RAG para Tu Viaje")
    parser.add_argument(
        "--question",
        type=str,
        default=None,
        help="Pregunta para consultar el sistema RAG.",
    )
    parser.add_argument(
        "--skip-sample-data",
        action="store_true",
        help="No crear datos de ejemplo en data/.",
    )
    args = parser.parse_args()

    if not os.getenv("OPENAI_API_KEY"):
        raise EnvironmentError(
            "Falta OPENAI_API_KEY en variables de entorno."
        )

    if not args.skip_sample_data:
        ensure_sample_data(DATA_DIR)

    print("[1/4] Cargando documentos desde data/ ...")
    documents = load_documents(DATA_DIR)

    print("[2/4] Dividiendo documentos en chunks ...")
    chunks = split_documents(documents)

    print("[3/4] Generando embeddings y almacenando en Chroma ...")
    vector_store = build_vector_store(chunks, CHROMA_DIR)

    print("[4/4] Construyendo cadena RetrievalQA ...")
    qa_chain = build_qa_chain(vector_store)

    if args.question:
        ask_question(qa_chain, args.question)
        return

    print("\nSistema listo. Escribe tu pregunta (o 'salir').")
    while True:
        question = input("\nPregunta: ").strip()
        if not question:
            continue
        if question.lower() in {"salir", "exit", "quit"}:
            print("Hasta luego.")
            break
        ask_question(qa_chain, question)


if __name__ == "__main__":
    main()
