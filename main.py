import os
import re
import json
import urllib.request
from pathlib import Path
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
import chromadb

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
REWRITE_MODEL = "qwen2.5:1.5b"  # Fast model for query rewriting

# Keep both models resident in memory between requests. Without this, Ollama
# can unload a model after its default idle window and pay full reload cost
# on your next message — explicit and generous here removes that risk.
KEEP_ALIVE = "30m"

# --- Relevance filtering ---
# ChromaDB's n_results ALWAYS returns that many chunks, even when nothing in
# the archive is actually close to the question — it returns "the N
# least-bad matches," not "N relevant matches." Without a cutoff, irrelevant
# chunks (wrong course entirely) get shown as "sources" and fed to the model
# as if they were real context, which is what caused the RB Trees -> branch
# prediction mixup.
#
# HOW TO TUNE THIS: the console prints every retrieved distance on each
# request. Ask a question you KNOW has good matching notes and note the
# distance of the good chunks. Ask something you know ISN'T in your archive
# and note those distances. Set MAX_RELEVANT_DISTANCE between the two —
# below the good numbers, above the bad ones.
MAX_RELEVANT_DISTANCE = 1.0

# Fewer chunks = less text to prefill before generation starts = faster
# first token. Dropped from 8 to 5 — the distance filter above already
# strips genuinely irrelevant ones, so this mostly trims marginal matches.
N_RESULTS = 5

# Skip the query-rewrite LLM call (a full extra round-trip) when the current
# message doesn't show signs of depending on prior context. Short messages
# and messages containing a pronoun are the cases that actually need
# rewriting; a long, already-specific question doesn't. This is a heuristic,
# not a guarantee — it can occasionally be wrong in either direction — but
# it removes a whole model call for the common case where it wasn't needed.
_PRONOUN_WORDS = {"it", "that", "this", "them", "those", "these", "he", "she", "they", "its"}


def _needs_rewrite(current_query: str) -> bool:
    words = re.findall(r"[a-zA-Z']+", current_query.lower())
    if len(words) <= 6:
        return True
    if any(w in _PRONOUN_WORDS for w in words):
        return True
    return False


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
    req_data = {"model": EMBED_MODEL, "prompt": text, "keep_alive": KEEP_ALIVE}
    req_obj = urllib.request.Request(
        "http://localhost:11434/api/embeddings",
        data=json.dumps(req_data).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req_obj, timeout=30) as response:
        body = json.loads(response.read().decode("utf-8"))
        return body["embedding"]


class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    messages: List[Message]


def get_standalone_query(messages: List[Message]):
    current_query = messages[-1].content

    # BYPASS 1: first message in the chat — nothing to resolve against.
    if len(messages) <= 1:
        return current_query

    # BYPASS 2: message doesn't look like it depends on prior context —
    # skip the extra LLM round-trip entirely.
    if not _needs_rewrite(current_query):
        return current_query

    # Otherwise, use the fast 1.5B model to rewrite the query
    history_text = "\n".join([f"{m.role}: {m.content}" for m in messages[:-1]])
    prompt = (
        "Given the conversation history, rewrite the latest question into a standalone query. "
        "Output ONLY a raw JSON object with a single key 'query'. Do not include markdown blocks, backticks, or extra text."
    )

    req_data = {
        "model": REWRITE_MODEL,
        "format": "json",
        "messages": [
            {"role": "system", "content": prompt},
            {"role": "user", "content": f"History:\n{history_text}\n\nLatest question: {current_query}"}
        ],
        "stream": False,
        "keep_alive": KEEP_ALIVE,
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
        with urllib.request.urlopen(req_obj, timeout=30) as response:
            res_body = json.loads(response.read().decode('utf-8'))
            content = res_body.get("message", {}).get("content", "{}")
            content = content.replace("```json", "").replace("```", "").strip()
            parsed = json.loads(content)
            return parsed.get("query", current_query)

    except Exception as e:
        print(f"Standalone query rewriting error: {e}")
        return current_query


_GREEK_WORDS = {
    "omega": r"\omega", "Omega": r"\Omega", "delta": r"\delta", "Delta": r"\Delta",
    "alpha": r"\alpha", "beta": r"\beta", "gamma": r"\gamma", "Gamma": r"\Gamma",
    "theta": r"\theta", "Theta": r"\Theta", "lambda": r"\lambda", "Lambda": r"\Lambda",
    "sigma": r"\sigma", "Sigma": r"\Sigma", "pi": r"\pi", "phi": r"\phi", "Phi": r"\Phi",
    "tau": r"\tau", "mu": r"\mu", "epsilon": r"\epsilon",
}


def _fix_math_content(content: str) -> str:
    """Repairs two specific, observed failure patterns inside a math block:
    (1) a Greek letter spelled out as a plain word (sometimes with a stray
        '|' where a '\\' should be — the model occasionally garbles the two,
        which look similar) instead of the proper LaTeX command, and
    (2) a trailing '^' or '_' with nothing after it, which is not just
        ugly — it's fatally invalid TeX that stops the ENTIRE block from
        rendering, which is why one bad symbol can blank out an otherwise
        correct equation.
    Only called on content already isolated between confirmed $$ delimiters,
    so there's no risk of it misfiring across separate expressions.
    """
    for word, latex in _GREEK_WORDS.items():
        content = re.sub(rf'(?<!\\)\|?\b{word}\b', lambda m, l=latex: l, content)
    content = re.sub(r'[\^_]\s*$', '', content.rstrip())
    return content


def clean_latex_syntax(text: str) -> str:
    """Converts \\[ \\] and \\( \\) LaTeX delimiters to $$ $$ / $ $ for MathJax.

    Deliberately does NOT touch anything already using $ or $$ delimiters —
    an earlier version tried to "clean up" existing $ math too, but that
    third regex pass couldn't reliably tell a $$ block boundary apart from
    two separate $ inline pairs, and would occasionally match across a
    block equation's own delimiters, corrupting it. Only handling the two
    backslash forms avoids that failure mode entirely.

    The one exception: content already inside a confirmed $$...$$ block
    (unambiguous boundaries, safe to touch) gets passed through
    _fix_math_content to repair the two failure patterns described above.
    """
    text = re.sub(r'\\\[\s*(.*?)\s*\\\]', r'\n$$\n\1\n$$\n', text, flags=re.DOTALL)
    text = re.sub(r'\\\(\s*(.*?)\s*\\\)', r'$\1$', text, flags=re.DOTALL)
    text = re.sub(
        r'\$\$\s*(.*?)\s*\$\$',
        lambda m: f"$$\n{_fix_math_content(m.group(1))}\n$$",
        text,
        flags=re.DOTALL,
    )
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
        n_results=N_RESULTS,
        include=["documents", "metadatas", "distances"],
    )

    retrieved_docs = results['documents'][0] if results['documents'] else []
    metadatas = results['metadatas'][0] if results['metadatas'] else []
    distances = results['distances'][0] if results.get('distances') else [0] * len(retrieved_docs)

    # Print every distance so you can see real numbers and tune
    # MAX_RELEVANT_DISTANCE from your own data, not a guess.
    print(f"\n[retrieval] search_query = {search_query!r}")
    for doc, meta, dist in zip(retrieved_docs, metadatas, distances):
        marker = "KEEP" if dist <= MAX_RELEVANT_DISTANCE else "drop"
        print(f"  [{marker}] distance={dist:.3f}  source={meta.get('source', '?')}")

    context_blocks = []
    sources = set()
    for doc, meta, dist in zip(retrieved_docs, metadatas, distances):
        if dist > MAX_RELEVANT_DISTANCE:
            continue  # not actually relevant — don't use it, don't cite it
        source_name = meta.get("source", "Unknown file")
        sources.add(source_name)
        context_blocks.append(f"[Source File: {source_name}]\n{doc}")

    context = "\n\n---\n\n".join(context_blocks) if context_blocks else "(no sufficiently relevant excerpts found)"

    system_prompt = (
        "You are an engineering tutor and AI assistant. You have three sources of knowledge: "
        "your own general knowledge, a full list of files in the course archive, and specific "
        "excerpts retrieved for this particular question (given as context below).\n\n"
        "How to use them:\n"
        "- The archive is organized by course: each file's course is the folder it lives in. When asked "
        "a broad question about the archive itself, answer using the FULL ARCHIVE STRUCTURE below.\n"
        "- If asked about specific content, use the excerpts ONLY if they are actually relevant to the "
        "question. If the excerpts say '(no sufficiently relevant excerpts found)' or are clearly about "
        "a different topic, ignore them completely and answer from your own knowledge instead — do not "
        "force an unrelated excerpt into your answer just because it was retrieved.\n"
        "- CRITICAL: never say 'I don't have information' or apologize for lacking data on a well-known "
        "academic or technical topic. If the archive excerpts don't help, that means you should answer "
        "fully from your own general knowledge instead — not that the answer doesn't exist. Only say you "
        "genuinely don't know if the question is about something specific to Youssef's personal notes "
        "that a general AI would have no way of knowing (e.g. his own grades, his own schedule).\n"
        "- If the question is general or trivial and unrelated to the archive, just answer from your own "
        "knowledge.\n\n"
        "Structure your answer cleanly using headings (### Title), paragraphs, and bullet points where it helps."
    )

    user_prompt = (
        f"Full archive structure (organized by course):\n{ARCHIVE_FILE_LIST}\n\n"
        f"Most relevant excerpts for this specific question (may or may not be relevant):\n{context}\n\n"
        f"Question: {user_query}"
    )

    # Cap history length. Without this, a long conversation eventually grows
    # large enough (combined with the archive listing + retrieved excerpts
    # resent on every turn) to exceed num_ctx — and when that happens, Ollama
    # silently drops content from the FRONT of the context, which can mean
    # your own system prompt gets truncated away. The model then behaves as
    # if it has no instructions and no archive at all, which is exactly the
    # "I don't have any context" failure this was causing.
    MAX_HISTORY_MESSAGES = 8  # last 4 exchanges
    trimmed_messages = req.messages[:-1][-MAX_HISTORY_MESSAGES:]
    history = [{"role": m.role, "content": m.content} for m in trimmed_messages]

    req_data = {
        "model": CHAT_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            *history,
            {"role": "user", "content": user_prompt}
        ],
        "stream": False,
        "keep_alive": KEEP_ALIVE,
        "options": {
            "num_ctx": 8192,
            "temperature": 0.1
        }
    }

    try:
        req_obj = urllib.request.Request(
            "http://localhost:11434/api/chat",
            data=json.dumps(req_data).encode('utf-8'),
            headers={'Content-Type': 'application/json'}
        )
        with urllib.request.urlopen(req_obj, timeout=120) as response:
            res_body = json.loads(response.read().decode('utf-8'))
            reply = res_body.get("message", {}).get("content", "Sorry, I couldn't generate a response.")
            reply = clean_latex_syntax(reply)

    except Exception as e:
        reply = f"Error communicating with local LLM server: {str(e)}"

    # sources is now empty whenever nothing passed the relevance filter —
    # the frontend already hides the "Sources:" line when the list is empty
    return {"reply": reply, "sources": list(sources)}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)