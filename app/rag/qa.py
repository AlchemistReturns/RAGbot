from langchain_community.llms import Ollama

SYSTEM_PROMPT = """You are a helpful assistant.
Answer the question using ONLY the provided context.
If the answer is not in the context, say "I don't know".
"""

def build_prompt(context: str, question: str) -> str:
    return f"""
{SYSTEM_PROMPT}

Context:
{context}

Question:
{question}

Answer:
"""
