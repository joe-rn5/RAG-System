import os
import re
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

EMBED_MODEL = "all-minilm"
CHAT_MODEL = "qwen2.5-coder:7b"


def build_archive_file_list():
    all_metadatas = collection.get(include=["metadatas"])["metadatas"]
    courses = {}
    for m in all_metadatas:
        course = m.get("course", "Uncategorized")
        fname = m.get("source", "Unknown file")
        courses.setdefault(course, set()).add(fname)

    archive_lines = []
    for course in sorted(courses.keys()):
        archive_lines.append(f"Course: {course}")
        for fname in sorted(courses[course]):
            archive_lines.append(f"  - {fname}")
    return "\n".join(archive_lines) if archive_lines else "(archive is empty)"


ARCHIVE_FILE_LIST = build_archive_file_list()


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


def get_standalone_query(messages: List[Message]) -> str:
    if len(messages) <= 1:
        return messages[-1].content

    history_text = "\n".join([f"{m.role}: {m.content}" for m in messages[-5:-1]])
    current_query = messages[-1].content

    prompt = (
        "You are a search query optimizer. Given the conversation history and the latest user question, "
        "rewrite the latest question into a single, standalone search query that replaces pronouns (like 'it', 'that', 'this') "
        "with their explicit subject. Respond strictly in JSON format with a single key 'query'."
    )

    req_data = {
        "model": CHAT_MODEL,
        "format": "json",
        "messages": [
            {"role": "system", "content": prompt},
            {"role": "user", "content": f"History:\n{history_text}\n\nLatest question: {current_query}"}
        ],
        "stream": False,
        "options": {
            "num_ctx": 2048,
            "temperature": 0.0
        }
    }

    try:
        req_obj = urllib.request.Request(
            "http://localhost:11434/api/chat",
            data=json.dumps(req_data).encode('utf-8'),
            headers={'Content-Type': 'application/json'}
        )
        with urllib.request.urlopen(req_obj) as response:
            res_body = json.loads(response.read().decode('utf-8'))
            content = res_body.get("message", {}).get("content", "{}")
            parsed = json.loads(content)
            return parsed.get("query", current_query)
    except Exception as e:
        print(f"Standalone query rewriting error: {e}")
        return current_query


def clean_latex_syntax(text: str) -> str:
    """Safely converts square brackets to block math and math parentheses to inline math."""
    # 1. Convert block square brackets to $$ ... $$
    text = re.sub(r'\[\s*(.*?)\s*\]', r'\n$$\n\1\n$$\n', text, flags=re.DOTALL)

    # 2. Convert inline variable function parentheses like ( x(t) ) or ( X(f) ) into $...$
    text = re.sub(r'\(\s*([A-Za-z]\s*\([^)]+\))\s*\)', r'$\1$', text)

    return text


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat")
def chat(req: ChatRequest):
    user_query = req.messages[-1].content

    # 1. Resolve context into a standalone query for ChromaDB
    search_query = get_standalone_query(req.messages)

    # 2. Search ChromaDB using the optimized query
    query_embedding = get_embedding(search_query)
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=8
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

    system_prompt = (
        "You are Youssef's engineering tutor and AI assistant. You have three sources of knowledge: "
        "your own general knowledge, a full list of files in Youssef's course archive, and specific "
        "excerpts retrieved for this particular question (given as context below).\n\n"
        "How to use them:\n"
        "- The archive is organized by course: each file's course is the folder it lives in. When Youssef "
        "asks a broad question about the archive itself, answer using the FULL ARCHIVE STRUCTURE below.\n"
        "- If Youssef asks about specific content, use the excerpts if they're actually relevant to the question.\n"
        "- If the question is general or trivial and unrelated to his archive, just answer from your own "
        "knowledge.\n\n"
        "Structure your answer cleanly using headings (### Title), paragraphs, and bullet points where it helps."
    )

    user_prompt = (
        f"Full archive structure (organized by course):\n{ARCHIVE_FILE_LIST}\n\n"
        f"Most relevant excerpts for this specific question (may or may not be relevant):\n{context}\n\n"
        f"Question: {user_query}"
    )

    history = [{"role": m.role, "content": m.content} for m in req.messages[:-1]]

    req_data = {
        "model": CHAT_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            *history,
            {"role": "user", "content": user_prompt}
        ],
        "stream": False,
        "options": {
            "num_ctx": 4096,
            "temperature": 0.1
        }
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

            # Programmatically convert square brackets to MathJax block equations
            reply = clean_latex_syntax(reply)

    except Exception as e:
        reply = f"Error communicating with local LLM server: {str(e)}"

    return {"reply": reply, "sources": list(sources)}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
