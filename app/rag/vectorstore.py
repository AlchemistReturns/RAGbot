import os
from langchain_community.vectorstores import FAISS

VECTOR_DIR = "vectorstore"
INDEX_FILE = os.path.join(VECTOR_DIR, "index.faiss")

def create_or_load_vectorstore(docs, embeddings):
    if os.path.exists(INDEX_FILE):
        print("Loading existing FAISS index...")
        return FAISS.load_local(
            VECTOR_DIR,
            embeddings,
            allow_dangerous_deserialization=True
        )

    print("Creating new FAISS index...")
    os.makedirs(VECTOR_DIR, exist_ok=True)
    db = FAISS.from_documents(docs, embeddings)
    db.save_local(VECTOR_DIR)
    return db
