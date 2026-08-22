# College Archive Assistant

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
3. On each question, **rewrites it into a standalone search query** using the
   conversation history — so a follow-up like "what's the equation for it?"
   gets resolved to what "it" actually refers to before searching
4. Retrieves the most relevant chunks using that rewritten query
5. Sends those chunks — plus a full list of every course/file in the archive
   and the real conversation history — to a local LLM
6. Returns an answer with a structured list of source files it actually drew
   from, rendered separately from the answer text

Retrieval first, generation second — answers are grounded in your actual
notes, not the model's general training data.

## Features

- **100% local** — embeddings and generation both run via Ollama. Nothing is
  sent anywhere.
- **Course-aware** — the archive's folder structure (one folder per course)
  is captured as metadata, so broad questions like "what courses do I have"
  are answered from the actual archive structure, not a biased sample of
  vector-search results.
- **Context-aware retrieval.** Vague follow-up questions don't just get
  passed to conversation memory — the search query itself is rewritten first
  (via a small LLM call that resolves pronouns like "it"/"that" against
  recent history), so retrieval actually finds the right chunks instead of
  searching for near-meaningless text like "what is the equation of it."
- **Structured source attribution** — the backend returns a `sources` list
  separately from the answer text, rendered as its own line under each
  response instead of being woven into the prose.
- **Math-aware** — PDF extraction preserves formulas, responses render LaTeX
  via MathJax, and a regex cleanup pass normalizes equations the model
  outputs with the wrong delimiters (e.g. plain brackets) before rendering,
  as a safety net on top of prompting.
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
| LLM | Local model via Ollama (`qwen2.5-coder:7b`) — used for both the chat answer and the standalone query rewrite |
| Packaging | PyInstaller (backend) + Tauri bundler (app) |

## Architecture

```
Tauri desktop window (HTML/CSS/JS)
            |
            | HTTP POST /chat  (full conversation history)
            v
FastAPI backend (bundled as a Tauri sidecar)
            |
            +--> Ollama: rewrite the question into a standalone search query
            |
            +--> ChromaDB  --- vector search using the rewritten query,
            |                  results tagged by course folder
            |
            +--> Ollama: generate the answer
                    (system prompt + archive structure + retrieved
                     excerpts + conversation history)
            |
            v
    regex LaTeX cleanup -> { reply, sources }
```

## Getting started

### Prerequisites

- macOS (Apple Silicon)
- [Ollama](https://ollama.com), with both models pulled:
  ```bash
  ollama pull qwen2.5-coder:7b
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

Edit `DATA_DIR` in `ingest.py` to point at your archive root, then:

```bash
python3 ingest.py
```

Re-run this any time you add or change files.

### 3. Run the backend in dev mode

```bash
python3 main.py
```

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
├── main.py                # FastAPI backend: /chat, /health, query rewriting, LaTeX cleanup
├── main.spec               # PyInstaller build config
├── rag-desktop/            # Tauri desktop app (frontend + Rust shell)
└── .gitignore
```

## Known limitations

- **Equation fidelity isn't perfect.** Local models in this size range can
  occasionally misreproduce complex equations from source material. For
  anything grade-critical, treat an answer as a pointer to *which file* has
  the information, not as the final answer — verify against the actual PDF.
- **Every chat message costs two LLM calls** (the standalone query rewrite,
  then the actual answer) rather than one — noticeably more latency per
  message than a simpler single-call design, in exchange for meaningfully
  better multi-turn retrieval.
- `ingest.py` rebuilds the entire vector database from scratch on every run
  rather than incrementally indexing only new/changed files.

## Roadmap

- [ ] Upload files directly from the app instead of a fixed folder
- [ ] Multimodal support — photos of handwritten equations/diagrams via OCR
      or a vision-capable local model
- [ ] Streaming responses
- [ ] Incremental ingestion instead of a full rebuild each time
- [ ] Hybrid (keyword + vector) search for better retrieval

## License

MIT
