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


# Built once at startup, not on every request — ingest.py only runs occasionally,
# so this only needs refreshing when the app restarts after a re-ingest.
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


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat")
def chat(req: ChatRequest):
    user_query = req.messages[-1].content

    query_embedding = get_embedding(user_query)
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
        "asks a broad question about the archive itself (e.g. 'what courses do I have', 'what am I taking', "
        "'list my materials'), answer using the FULL ARCHIVE STRUCTURE below — read off the distinct 'Course:' "
        "names, don't guess from file content. The excerpts are only a handful of chunks and will never cover "
        "everything.\n"
        "- If Youssef asks about specific content (e.g. 'explain X', 'what does my note say about Y'), "
        "use the excerpts if they're actually relevant to the question.\n"
        "- If the question is general or trivial and unrelated to his archive, just answer from your own "
        "knowledge.\n\n"
        "When you do draw on archive content, you may mention the source file briefly (e.g. a short "
        "'(from Filename.pdf)'), but don't make the citation the focus of the response or repeat it "
        "for every sentence — one light mention is enough. Never narrate your own decision process out "
        "loud (don't say things like 'since this is general, I'll use my own knowledge').\n"
        "Structure your answer cleanly using headings (### Title), paragraphs, and bullet points where "
        "it helps.\n\n"
        "MATH FORMATTING — this is important, follow it exactly: any equation, formula, or variable must "
        "be written in LaTeX, never as plain unicode symbols. Wrap inline math in single dollar signs and "
        "block equations in double dollar signs.\n"
        "Correct: $\\Delta\\omega$, $e^{-j\\omega t}$, $$y(t) = x(t)\\cos(\\Delta\\omega t)$$\n"
        "Incorrect: Δω, e^-jωt, y(t) = x(t) cos(Δωt) — never output math this way.\n"
        "Also incorrect: [ y(t) = x(t) cos(\\omega t) ] — square brackets are NOT a valid math delimiter here "
        "and will not render. Only $ and $$ work.\n\n"
        "EQUATION FIDELITY — critical: when an equation appears in the excerpts below, copy it exactly as "
        "written there. Do not re-derive it, simplify it, or reconstruct it from your own memory of the "
        "topic — that is how errors get introduced. If the excerpts don't contain the full equation you "
        "need, say so explicitly rather than filling the gap yourself."
    )

    user_prompt = (
        f"Full archive structure (organized by course):\n{ARCHIVE_FILE_LIST}\n\n"
        f"Most relevant excerpts for this specific question (may or may not be relevant):\n{context}\n\n"
        f"Question: {user_query}"
    )

    # Prior turns, unmodified — only the current (last) turn gets the RAG-augmented prompt.
    # Without this, every message was being treated as a context-free, isolated question.
    history = [{"role": m.role, "content": m.content} for m in req.messages[:-1]]

    req_data = {
        "model": "llama3.2:latest",
        "messages": [
            {"role": "system", "content": system_prompt},
            *history,
            {"role": "user", "content": user_prompt}
        ],
        "stream": False,
        "options": {
            "num_ctx": 8192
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
    except Exception as e:
        reply = f"Error communicating with local LLM server: {str(e)}"

    return {"reply": reply}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)