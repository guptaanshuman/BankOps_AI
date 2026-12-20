from dataclasses import dataclass
from pathlib import Path
import os
from dotenv import load_dotenv

@dataclass
class Settings:
    api_key: str
    endpoint: str
    api_version: str
    chat_deployment: str
    embedding_deployment: str
    persist_dir: str
    kb_dir: str
    audit_path: str
    top_k: int

def load_settings() -> Settings:
    load_dotenv()
    return Settings(
        api_key=os.getenv("AZURE_OPENAI_API_KEY", ""),
        endpoint=os.getenv("AZURE_OPENAI_ENDPOINT", ""),
        api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21"),
        chat_deployment=os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT", ""),
        embedding_deployment=os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", ""),
        persist_dir=os.getenv("CHROMA_PERSIST_DIRECTORY", "./chroma_db"),
        kb_dir=os.getenv("KNOWLEDGE_BASE_DIR", "./data/knowledge_base"),
        audit_path=os.getenv("AUDIT_LOG_PATH", "./logs/audit.jsonl"),
        top_k=int(os.getenv("TOP_K", "4")),
    )

def azure_ready(s: Settings) -> bool:
    return all([s.api_key, s.endpoint, s.chat_deployment, s.embedding_deployment])
