import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
import chromadb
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

EMBED_MODEL = "all-minilm"  # must match what ingest.py used


def get_embedding(text):
    req_data = {"model": EMBED_MODEL, "prompt": text}
    req_obj = urllib.request.Request(
        "http://localhost:11434/api/embeddings",
        data=json.dumps(req_data).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req_obj) as response:
        body = json.loads(response.read().decode("utf-8"))
        return body["embedding"]


class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    messages: List[Message]


@app.post("/chat")
def chat(req: ChatRequest):
    user_query = req.messages[-1].content

    query_embedding = get_embedding(user_query)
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

    system_prompt = (
        "You are Youssef's engineering tutor and AI assistant. You have two sources of knowledge: "
        "your own general knowledge, and Youssef's personal course archive (given as context below, if any was retrieved).\n\n"
        "Decide which one to use based on the question itself:\n"
        "- If the question is general, trivial, or not something Youssef's own notes would specifically cover "
        "(basic definitions, casual conversation, general reasoning, math that doesn't depend on his materials), "
        "just answer directly from your own knowledge. Do not mention or reference the archive at all in that case.\n"
        "- If the question is genuinely about Youssef's coursework AND the context below actually contains relevant "
        "material, base your answer on that context and explicitly state the exact source file name where you found "
        "it (e.g. 'Analog_project.pdf').\n\n"
        "Never cite a source file unless your answer genuinely came from the context below — an irrelevant retrieved "
        "chunk should be ignored, not force-fitted into the answer.\n"
        "Never narrate this decision process itself — don't say things like 'since this is a general question, "
        "I'll answer from my own knowledge.' Just answer directly, as if the question were simply asked to you.\n"
        "Structure your answer cleanly using headings (### Title), paragraphs, and bullet points where it helps. "
        "Format any mathematical equations, formulas, or variables using LaTeX ($inline$ or $$block$$)."
    )

    user_prompt = (
        f"Context from Youssef's course archive (may or may not be relevant to this specific question):\n{context}\n\n"
        f"Question: {user_query}"
    )

    req_data = {
        "model": "llama3.2:latest",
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