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
3. On each question, retrieves the most relevant chunks
4. Sends those chunks — plus a full list of every course/file in your archive
   — to a local LLM
5. Returns an answer that distinguishes between "explain this specific
   content" questions and "what's in my archive overall" questions, citing
   source files where relevant

Retrieval first, generation second — answers are grounded in your actual
notes, not the model's general training data.

## Features

- **100% local** — embeddings and generation both run via Ollama. Nothing is
  sent anywhere.
- **Course-aware** — the archive's folder structure (one folder per course)
  is captured as metadata, so broad questions like "what courses do I have"
  are answered from the actual archive structure, not a biased sample of
  vector-search results.
- **Conversation memory** — follow-up questions ("what about the equation
  for that?") use the full conversation history, not just the latest message
  in isolation.
- **Source attribution** — cites the file an answer came from, without
  making every response a wall of citations for questions that don't need
  one.
- **Math-aware** — PDF extraction preserves formulas, and responses render
  proper LaTeX via MathJax.
- **Native desktop app** — packaged with Tauri v2. The Python backend runs
  as a bundled sidecar process that starts and stops with the app; the UI
  waits for a `/health` check before enabling input, so there's no
  race-condition error on launch.
- **Typing effect + readiness indicator** — responses appear progressively
  rather than all at once, and a status dot shows when the backend is still
  starting up.

## Tech stack

| Layer | Technology |
|---|---|
| Desktop shell | Tauri v2 (Rust) |
| Frontend | HTML / CSS / vanilla JS, marked.js for Markdown, MathJax for LaTeX |
| Backend | FastAPI |
| PDF extraction | PyMuPDF (`fitz`) |
| Embeddings | Ollama (`all-minilm`) |
| Vector store | ChromaDB |
| LLM | Local model via Ollama (default: `llama3.2`) |
| Packaging | PyInstaller (backend) + Tauri bundler (app) |

## Architecture

```
Tauri desktop window (HTML/CSS/JS)
            |
            | HTTP POST /chat  (full conversation history)
            v
FastAPI backend (bundled as a Tauri sidecar)
            |
            +--> ChromaDB  --- vector search over indexed notes,
            |                  tagged by course folder
            |
            +--> Ollama (localhost:11434)
                    - all-minilm for embeddings
                    - llama3.2 for generation
```

## Getting started

### Prerequisites

- macOS (Apple Silicon)
- [Ollama](https://ollama.com), with both models pulled:
  ```bash
  ollama pull llama3.2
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
npm run tauri build
```

Test `./dist/main` standalone before wiring it into Tauri — catching a
broken binary here is much faster than debugging it through the full app.

## Project structure

```
RAG-System/
├── ingest.py             # PDF → chunks → embeddings → ChromaDB, course-aware
├── main.py                # FastAPI backend: /chat, /health
├── main.spec               # PyInstaller build config
├── rag-desktop/            # Tauri desktop app (frontend + Rust shell)
└── .gitignore
```

## Known limitations

- **Equation fidelity isn't perfect.** Local models in the 3B-7B range
  (this project uses `llama3.2`) can occasionally misreproduce complex
  equations from source material, especially when different phrasings of a
  question retrieve different chunks. For anything grade-critical, treat
  this as a pointer to *which file* has the answer, not as the final
  answer — verify against the actual PDF.
- Retrieval is chunk-based (top-k vector similarity) with a separate
  full-archive listing for broad questions; there's no hybrid (keyword +
  vector) search yet.

## Roadmap

- [ ] Upload files directly from the app instead of a fixed folder
- [ ] Multimodal support — photos of handwritten equations/diagrams via OCR
      or a vision-capable local model
- [ ] Streaming responses
- [ ] Show the raw retrieved excerpt alongside the model's answer, so
      equation-heavy questions can always be cross-checked against the
      literal source text
- [ ] Hybrid (keyword + vector) search for better retrieval

## License

MIT
