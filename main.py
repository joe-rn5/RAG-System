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


@app.get("/health")
def health():
    return {"status": "ok"}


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

    # Full inventory of the archive, for broad questions vector search alone can't answer
    # (e.g. "what courses do I have") — chunk similarity search will never surface this,
    # since the answer isn't textually similar to any single chunk's content.
    all_metadatas = collection.get(include=["metadatas"])["metadatas"]
    all_sources = sorted(set(m.get("source", "Unknown file") for m in all_metadatas))
    archive_file_list = "\n".join(f"- {f}" for f in all_sources) if all_sources else "(archive is empty)"

    system_prompt = (
        "You are Youssef's engineering tutor and AI assistant. You have three sources of knowledge: "
        "your own general knowledge, a full list of files in Youssef's course archive, and specific "
        "excerpts retrieved for this particular question (given as context below).\n\n"
        "How to use them:\n"
        "- If Youssef asks a broad question about the archive itself (e.g. 'what courses do I have', "
        "'what files do you have', 'list my materials'), answer using the FULL FILE LIST — the excerpts "
        "are only a handful of chunks and will never cover everything in the archive.\n"
        "- If Youssef asks about specific content (e.g. 'explain X', 'what does my note say about Y'), "
        "use the excerpts if they're actually relevant to the question.\n"
        "- If the question is general or trivial and unrelated to his archive, just answer from your own "
        "knowledge.\n\n"
        "When you do draw on archive content, you may mention the source file briefly (e.g. a short "
        "'(from Filename.pdf)'), but don't make the citation the focus of the response or repeat it "
        "for every sentence — one light mention is enough. Never narrate your own decision process out "
        "loud (don't say things like 'since this is general, I'll use my own knowledge').\n"
        "Structure your answer cleanly using headings (### Title), paragraphs, and bullet points where "
        "it helps. Format math using LaTeX ($inline$ or $$block$$)."
    )

    user_prompt = (
        f"Full list of files currently in Youssef's archive:\n{archive_file_list}\n\n"
        f"Most relevant excerpts for this specific question (may or may not be relevant):\n{context}\n\n"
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