from bankops.config import load_settings, azure_ready
from bankops.knowledge_base import build_vector_store

if __name__ == "__main__":
    settings = load_settings()
    if not azure_ready(settings):
        raise SystemExit("Azure config incomplete. Set API key, endpoint, chat deployment and embedding deployment in .env.")
    store, count = build_vector_store(settings)
    print(f"Indexed {count} chunks into ChromaDB at {settings.persist_dir}")
