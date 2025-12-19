from langchain_community.embeddings import OllamaEmbeddings
import os


def get_embedding_model(model_name: str = None):
    """Return an OllamaEmbeddings instance.

    model_name can be provided directly or via the EMBEDDING_MODEL env var.
    Defaults to "nomic-embed-text".
    """
    model = model_name or os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
    return OllamaEmbeddings(
        model=model,
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    )


# Backwards compatibility: module-level instance
embeddings = get_embedding_model()
