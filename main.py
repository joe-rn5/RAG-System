import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
import chromadb
from sentence_transformers import SentenceTransformer
from pathlib import Path
import urllib.request
import json

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path.home() / "Documents" / "RAG-System-Data"
CHROMA_PATH = str(BASE_DIR / "chroma_db")

client = chromadb.PersistentClient(path=CHROMA_PATH)
collection = client.get_or_create_collection("course_notes")
model = SentenceTransformer("all-MiniLM-L6-v2")


class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    messages: List[Message]


@app.post("/chat")
def chat(req: ChatRequest):
    user_query = req.messages[-1].content

    # Vector search in ChromaDB
    query_embedding = model.encode(user_query).tolist()
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=4
    )

    retrieved_docs = results['documents'][0] if results['documents'] else []
    metadatas = results['metadatas'][0] if results['metadatas'] else []

    context_blocks = []
    sources = set()
    for doc, meta in zip(retrieved_docs, metadatas):
        source_name = meta.get("source", "Unknown file")
        sources.add(source_name)
        context_blocks.append(f"[Source File: {source_name}]\n{doc}")

    context = "\n\n---\n\n".join(context_blocks)
    source_list_str = ", ".join(sources) if sources else "None"

    # System instruction and prompt payload matching Ollama's chat format
    system_prompt = (
        "You are a friendly, highly intelligent AI companion and engineering tutor for Youssef. "
        "If the user asks an academic question, use the provided course notes context below to answer. "
        "CRITICAL REQUIREMENT: You MUST explicitly state the exact source file name and path where this information was found (e.g., 'Analog_project.pdf'). "
        "Structure your answer cleanly using headings (### Title), paragraphs, and bullet points. "
        "Format any mathematical equations, formulas, or variables using LaTeX ($inline$ or $$block$$)."
    )

    user_prompt = f"Context from Course Notes:\n{context}\n\nIdentified Source Files: {source_list_str}\n\nQuestion: {user_query}"

    # Ollama standard /api/chat payload structure
    req_data = {
        "model": "llama3",  # Or your specific installed model name like llama3.2
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        "stream": False
    }

    try:
        req_obj = urllib.request.Request(
            "http://localhost:11434/api/chat",
            data=json.dumps(req_data).encode('utf-8'),
            headers={'Content-Type': 'application/json'}
        )
        with urllib.request.urlopen(req_obj) as response:
            res_body = json.loads(response.read().decode('utf-8'))
            reply = res_body.get("message", {}).get("content", "Sorry, I couldn't generate a response.")
    except Exception as e:
        reply = f"Error communicating with local LLM server: {str(e)}"

    return {"reply": reply}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)