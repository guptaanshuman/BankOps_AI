from pathlib import Path
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import AzureOpenAIEmbeddings, OpenAIEmbeddings
from langchain_chroma import Chroma

def load_documents(folder: str) -> list[Document]:
    docs = []
    for path in Path(folder).rglob("*"):
        if not path.is_file() or path.suffix.lower() not in {".txt", ".md"}:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore").strip()
        if text:
            docs.append(Document(page_content=text, metadata={
                "source": path.name,
                "source_path": str(path),
                "source_id": next((line.split(":",1)[1].strip() for line in text.splitlines()
                                   if line.lower().startswith("source id:")), path.stem)
            }))
    return docs

def _create_embeddings(settings) -> AzureOpenAIEmbeddings:
    endpoint = settings.endpoint.rstrip("/")
    if "openai.azure.com" in endpoint:
        return AzureOpenAIEmbeddings(
            azure_deployment=settings.embedding_deployment,
            azure_endpoint=endpoint,
            api_key=settings.api_key,
            api_version=settings.api_version,
        )
    return OpenAIEmbeddings(
        model=settings.embedding_deployment,
        base_url=f"{endpoint}/deployments/{settings.embedding_deployment}",
        api_key=settings.api_key,
        default_headers={"api-key": settings.api_key},
        default_query={"api-version": settings.api_version},
    )

def build_vector_store(settings):
    docs = load_documents(settings.kb_dir)
    if not docs:
        raise RuntimeError(f"No .txt/.md knowledge documents found in {settings.kb_dir}")
    splitter = RecursiveCharacterTextSplitter(chunk_size=850, chunk_overlap=120)
    chunks = splitter.split_documents(docs)
    embeddings = _create_embeddings(settings)
    # Rebuild collection to prevent stale chunks after the source docs change.
    store = Chroma(
        collection_name="bankops_knowledge",
        embedding_function=embeddings,
        persist_directory=settings.persist_dir,
    )
    existing = store.get()
    if existing and existing.get("ids"):
        store.delete(ids=existing["ids"])
    store.add_documents(chunks)
    return store, len(chunks)

def open_vector_store(settings):
    embeddings = _create_embeddings(settings)
    return Chroma(
        collection_name="bankops_knowledge",
        embedding_function=embeddings,
        persist_directory=settings.persist_dir,
    )
