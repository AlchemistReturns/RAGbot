from app.rag.qa import build_prompt
import os
from langchain_community.llms import Ollama

def create_rag_answer(vectorstore, question: str) -> str:
    # 1️⃣ Retrieve documents
    docs = vectorstore.similarity_search(question, k=3)

    # 2️⃣ Combine context
    context = "\n\n".join([doc.page_content for doc in docs])

    # 3️⃣ Build prompt
    prompt = build_prompt(context, question)

    # 4️⃣ Call LLM
    llm = Ollama(
        model="tinyllama",
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    )

    try:
        return llm.invoke(prompt)
    except Exception as e:
        # Provide a clearer error message for common Ollama 404 / model-not-found cases
        msg = str(e).lower()
        if "404" in msg or "not found" in msg or "model" in msg and "not" in msg:
            raise RuntimeError(
                "Ollama returned a 404 / model-not-found error for model 'tinyllama'.\n"
                "Make sure the Ollama server is running and the model is pulled locally, e.g.:\n"
                "  ollama pull tinyllama\n\n"
                "If you're running the app in Docker, prefer using `docker-compose up` (the repo includes an Ollama service that pulls models), or run an Ollama container and point `OLLAMA_BASE_URL` to it (e.g., http://ollama:11434 or http://host.docker.internal:11434 on Docker Desktop).\n\n"
                f"Original error: {e}"
            )
        raise
