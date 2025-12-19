from fastapi import FastAPI
from app.schemas import ChatRequest, ChatResponse

from app.rag.loader import load_pdf
from app.rag.chunker import split_documents
from app.rag.embeddings import get_embedding_model
from app.rag.vectorstore import create_or_load_vectorstore
from app.rag.chain import create_rag_answer

app = FastAPI()

# Startup pipeline
docs = load_pdf("data/data_file.pdf")
chunks = split_documents(docs)
embeddings = get_embedding_model()
vectorstore = create_or_load_vectorstore(chunks, embeddings)


@app.post("/chat")
def chat(request: ChatRequest):
    answer = create_rag_answer(vectorstore, request.question)
    return {"answer": answer}
