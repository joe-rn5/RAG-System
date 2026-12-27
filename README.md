# College Archive RAG

![Python](https://img.shields.io/badge/python-3.12-blue)
![Backend](https://img.shields.io/badge/backend-FastAPI-teal)
![LLM](https://img.shields.io/badge/LLM-Ollama-orange)
![Desktop](https://img.shields.io/badge/desktop-Tauri%20v2-purple)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

A fully local, privacy-focused desktop app that answers questions about your
own course notes — grounded in the actual files, with source attribution,
not guesses. No API keys, no cloud calls, no account. Embeddings, vector
search, and generation all run on-device via [Ollama](https://ollama.com).

---

## What it does

Point it at a folder of course PDFs, organized into one subfolder per course.
It:

1. Extracts and chunks the text from every PDF
2. Embeds each chunk locally (via Ollama) and stores it in a vector database,
   tagged with which course folder it came from
3. On follow-up questions that depend on prior context (short questions, or
   ones containing a pronoun like "it"/"that"), **rewrites the question into
   a standalone search query** using a small, fast model — so "what's the
   equation for it?" gets resolved to what "it" actually refers to before
   searching. Already-specific questions skip this step entirely to save
   the extra round-trip.
4. Retrieves the most relevant chunks, **discarding any that aren't
   actually close enough to be relevant** rather than blindly using
   whatever ChromaDB returns
5. Sends the surviving chunks — plus a full list of every course/file in
   the archive and recent conversation history — to a local LLM, with
   explicit instructions to answer from its own knowledge (never to just
   say "I don't have information") whenever nothing relevant was retrieved
6. Returns an answer with a structured list of source files it actually
   drew from — empty when nothing passed the relevance check, so you're
   never shown a citation for content that wasn't actually used

Retrieval first, generation second — answers are grounded in your actual
notes when relevant material exists, and fall back to the model's own
knowledge honestly when it doesn't, rather than fabricating a connection to
an unrelated file.

## Features

- **100% local** — embeddings and generation both run via Ollama. Nothing is
  sent anywhere.
- **Course-aware** — the archive's folder structure (one folder per course)
  is captured as metadata, so broad questions like "what courses do I have"
  are answered from the actual archive structure, not a biased sample of
  vector-search results.
- **Context-aware retrieval, without paying for it every time.** Vague
  follow-ups get their query rewritten using conversation history before
  searching; already-specific questions skip that extra model call
  entirely.
- **Relevance filtering.** Retrieved chunks below a similarity threshold are
  dropped from both the model's context and the displayed sources —
  irrelevant matches don't get cited just because they were the closest
  thing ChromaDB could find.
- **Structured source attribution** — the backend returns a `sources` list
  separately from the answer text, rendered as its own line under each
  response instead of being woven into the prose.
- **Math-aware** — PDF extraction preserves formulas, responses render LaTeX
  via MathJax, and a cleanup pass fixes two specific observed failure
  patterns (spelled-out Greek letters, dangling superscript operators that
  would otherwise break an entire equation block) on top of delimiter
  normalization.
- **Bounded context growth.** Conversation history sent to the model is
  capped at the most recent exchanges, so a long chat session can't
  eventually grow large enough to push the system prompt itself out of the
  context window.
- **Native desktop app** — packaged with Tauri v2. The Python backend runs
  as a bundled sidecar process; the UI waits for a `/health` check before
  enabling input, so there's no race-condition error on launch.

## Tech stack

| Layer | Technology |
|---|---|
| Desktop shell | Tauri v2 (Rust) |
| Frontend | HTML / CSS / vanilla JS, marked.js for Markdown, MathJax for LaTeX |
| Backend | FastAPI |
| PDF extraction | PyMuPDF (`fitz`) |
| Embeddings | Ollama (`all-minilm`) |
| Vector store | ChromaDB |
| Query rewriting | Ollama (`qwen2.5:1.5b`) — small/fast, used only when a question actually depends on prior context |
| Answer generation | Ollama (`qwen2.5-coder:7b`) |
| Packaging | PyInstaller (backend) + Tauri bundler (app) |

## Architecture

```
Tauri desktop window (HTML/CSS/JS)
            |
            | HTTP POST /chat  (conversation history, most recent N messages)
            v
FastAPI backend (bundled as a Tauri sidecar)
            |
            +--> [conditional] Ollama qwen2.5:1.5b: rewrite into a
            |     standalone search query (skipped for already-specific,
            |     self-contained questions)
            |
            +--> ChromaDB: vector search, results tagged by course folder,
            |     filtered by relevance distance
            |
            +--> Ollama qwen2.5-coder:7b: generate the answer
                    (system prompt + archive structure + relevant
                     excerpts only + recent history)
            |
            v
    LaTeX cleanup -> { reply, sources (only truly relevant ones) }
```

## Getting started

### Prerequisites

- macOS (Apple Silicon)
- [Ollama](https://ollama.com), with all three models pulled:
  ```bash
  ollama pull qwen2.5-coder:7b
  ollama pull qwen2.5:1.5b
  ollama pull all-minilm
  ```
- Python 3.12+
- Node.js + npm

### 1. Set up the backend

```bash
python3 -m venv venv
source venv/bin/activate
pip install fastapi uvicorn chromadb pymupdf
```

### 2. Index your notes

Your archive should be organized with one subfolder per course — the folder
name becomes the course name the assistant knows about:

```
College Archive/
├── Systems Programming/
│   └── lect08-week7.pdf
├── DSP/
│   └── Analog_project.pdf
└── ...
```

The default archive path is `/Users/youssef_ramadan/College Archive`. To use a
different location, set `RAG_ARCHIVE_DIR` to the archive root, then:

```bash
RAG_ARCHIVE_DIR="/path/to/College Archive" python3 ingest.py
```

Use `ingest.py` when you need to create or completely rebuild the initial
index. After the desktop backend starts, it watches the archive folder every
30 seconds and incrementally indexes stable new or changed PDFs and removes
deleted PDFs. It waits for a file's size and modification time to settle
before indexing, so a PDF being copied is not read halfway through. Keep
Ollama running; the app uses the existing `all-minilm` embedding model for
updates. If a PDF cannot be read, the app reports the file in its archive
sync status and retries on the next pass.
Scanned pages need the Tesseract OCR executable. On Apple Silicon, the app
checks `/opt/homebrew/bin/tesseract` directly, which keeps OCR working even
when macOS launches the app without Homebrew's directory in `PATH`.

Chat history is saved locally in the app on this Mac. The sidebar keeps the
50 most recent conversations, and you can reopen or delete them there.

### 3. Run the backend in dev mode

```bash
python3 main.py
```

Retrieval decisions are logged to the console on every request — the
rewritten search query and each candidate chunk's distance with a
KEEP/drop marker — useful for tuning `MAX_RELEVANT_DISTANCE` in `main.py`
against your own archive.

### 4. Run the desktop app

```bash
cd rag-desktop
npm install
npm run tauri dev
```

### Building a distributable app

```bash
./venv/bin/pyinstaller --onefile \
  --collect-all chromadb \
  --collect-all onnxruntime \
  --collect-all tokenizers \
  main.py

cp dist/main src-tauri/binaries/backend-aarch64-apple-darwin
cd rag-desktop
rm -rf src-tauri/target/release/bundle
npm run tauri build
```

Test `./dist/main` standalone before wiring it into Tauri — catching a
broken binary here is much faster than debugging it through the full app.

## Project structure

```
RAG-System/
├── ingest.py             # PDF → chunks → embeddings → ChromaDB, course-aware
├── main.py                # FastAPI backend: /chat, /health, query rewriting,
│                            relevance filtering, LaTeX cleanup
├── main.spec               # PyInstaller build config
├── analyze_project.py      # Measures the real running system (archive stats,
│                            latency, model memory) and writes a report + plots
├── rag-desktop/            # Tauri desktop app (frontend + Rust shell)
└── .gitignore
```

## Known limitations

- **Equation fidelity isn't perfect.** Local models in this size range can
  occasionally misreproduce complex equations from source material —
  wrong content, not just formatting. For anything grade-critical, treat
  an answer as a pointer to *which file* has the information, not as the
  final answer — verify against the actual PDF.
- **Latency is dominated by the generation model itself**, not by the
  pipeline around it — a 7B local model producing a long, detailed answer
  is the actual bottleneck. Skipping the rewrite step on simple questions
  and trimming retrieved context both help modestly; streaming improves
  perceived speed but does not reduce total generation time.
- Follow-up questions still depend on the query-rewrite step correctly
  resolving what a pronoun refers to. It's a heuristic-triggered LLM call,
  not a guarantee — occasionally a vague follow-up won't retrieve the
  right chunks even when the underlying content exists.
- Chat history is stored in local app storage and does not sync between
  devices.

