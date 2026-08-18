# Building a RAG System Over Your Course Notes — 2-Day Guide

## What you're actually building
A chatbot that answers questions using YOUR course files — not by guessing from
general training data, but by first **retrieving** the actual relevant paragraphs
from your notes, then generating an answer grounded in them. That's what "RAG"
(Retrieval-Augmented Generation) means: Retrieval + Augmented Generation.

100% software. Runs entirely on your Mac. No external hardware.

**What you need before starting:**
- Your Mac, with Python and Ollama already installed (from your other project)
- A folder of PDF files — lecture notes, slides, anything. Any subject works.
- ~2 days of focused time

---

## DAY 1 — Retrieval (make the computer find the right text)

### Step 1: Create the project

```bash
mkdir rag-project && cd rag-project
python3 -m venv venv
source venv/bin/activate
```

### Step 2: Install what you need

```bash
pip install chromadb pypdf sentence-transformers fastapi uvicorn ollama
```

What each one does:
- `chromadb` — a vector database. Stores text as searchable numbers.
- `pypdf` — pulls raw text out of PDF files.
- `sentence-transformers` — turns a sentence into a list of numbers ("embedding")
  that captures its meaning, so similar meanings end up as similar numbers.
- `fastapi` / `uvicorn` — same web server tech as your other project.
- `ollama` — talks to your local model to generate the final answer.

### Step 3: Add your course files

```bash
mkdir data
```

Drag your PDF notes into `rag-project/data/`. Start with 2-3 files, not your
whole library — you can add more later once it's working.

### Step 4: Write the ingestion script

Create a file called `ingest.py`:

```python
import os
import glob
from pypdf import PdfReader
import chromadb
from sentence_transformers import SentenceTransformer

DATA_DIR = "data"
CHUNK_SIZE = 500      # characters per chunk
CHUNK_OVERLAP = 50    # overlap so we don't cut a sentence in half between chunks


def extract_text_from_pdf(path):
    reader = PdfReader(path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    return text


def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks


def main():
    client = chromadb.PersistentClient(path="chroma_db")
    collection = client.get_or_create_collection("course_notes")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    pdf_files = glob.glob(os.path.join(DATA_DIR, "*.pdf"))
    if not pdf_files:
        print(f"No PDFs found in {DATA_DIR}/ — add some files first.")
        return

    chunk_id = 0
    for pdf_path in pdf_files:
        filename = os.path.basename(pdf_path)
        print(f"Processing {filename}...")
        text = extract_text_from_pdf(pdf_path)
        chunks = chunk_text(text)
        for chunk in chunks:
            if not chunk.strip():
                continue
            embedding = model.encode(chunk).tolist()
            collection.add(
                ids=[f"chunk_{chunk_id}"],
                embeddings=[embedding],
                documents=[chunk],
                metadatas=[{"source": filename}],
            )
            chunk_id += 1

    print(f"Done. Indexed {chunk_id} chunks from {len(pdf_files)} files.")


if __name__ == "__main__":
    main()
```

Run it:

```bash
python3 ingest.py
```

You should see it process each PDF and print a final chunk count. This creates
a `chroma_db/` folder — that's your database, don't delete it.

**What just happened:** every ~500 characters of your notes got turned into a
list of numbers and stored, tagged with which file it came from.

### Step 5: Test that retrieval actually works

Create `test_retrieval.py`:

```python
import chromadb
from sentence_transformers import SentenceTransformer

client = chromadb.PersistentClient(path="chroma_db")
collection = client.get_collection("course_notes")
model = SentenceTransformer("all-MiniLM-L6-v2")

query = input("Ask a question: ")
query_embedding = model.encode(query).tolist()

results = collection.query(query_embeddings=[query_embedding], n_results=3)

for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
    print(f"\n--- From {meta['source']} ---")
    print(doc[:300])
```

Run it:

```bash
python3 test_retrieval.py
```

Type a question about something actually in your notes. If you see relevant
text printed back, **Day 1 is done** — you've built working semantic search.
If the results look irrelevant, your chunks might be too big/small or the PDF
text extraction pulled garbled text — check what `extract_text_from_pdf`
actually pulled out before troubleshooting further.

---

## DAY 2 — Generation (make it actually answer, not just find text)

### Step 6: Confirm your Ollama model name

```bash
ollama list
```

Pick a general-purpose chat model from the list (not a code-only model —
those tend to follow conversational instructions worse). If you don't have
one:

```bash
ollama pull llama3.2
```

### Step 7: Build the API

Create `main.py`:

```python
import chromadb
from sentence_transformers import SentenceTransformer
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import ollama

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

client = chromadb.PersistentClient(path="chroma_db")
collection = client.get_collection("course_notes")
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

OLLAMA_MODEL = "llama3.2"  # match whatever `ollama list` showed you


class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    messages: list[Message]


@app.post("/chat")
def chat(request: ChatRequest):
    question = request.messages[-1].content

    query_embedding = embed_model.encode(question).tolist()
    results = collection.query(query_embeddings=[query_embedding], n_results=3)

    context_chunks = results["documents"][0]
    sources = [m["source"] for m in results["metadatas"][0]]
    context = "\n\n---\n\n".join(context_chunks)

    prompt = f"""Answer the question using ONLY the context below. \
If the context doesn't contain the answer, say so honestly instead of guessing.

Context:
{context}

Question: {question}"""

    response = ollama.chat(model=OLLAMA_MODEL, messages=[
        {"role": "user", "content": prompt}
    ])

    answer = response["message"]["content"]
    return {"reply": answer, "sources": list(set(sources))}
```

Run it:

```bash
uvicorn main:app --port 8000 --reload
```

### Step 8: Reuse your existing chat widget

Copy `index.html`, `style.css`, and `chat.js` from your AI agent project into
this one. In `chat.js`, the only change needed:

```js
const API_URL = "http://localhost:8000/chat";
```

Open `index.html` in your browser and ask it something from your actual notes.
If the answer references real content from your PDFs, the whole pipeline works.

### Step 9: Do a small honest evaluation

Write down 5 questions you already know the answer to from your notes. Ask the
bot each one. Mark right/wrong yourself. Put the real results (however they
turn out) in your README — this is what makes the project credible instead of
just "trust me, it works."

### Step 10: Push it to GitHub

Create `.gitignore` first — **don't commit your course PDFs**, they're likely
copyrighted lecture material you shouldn't publish publicly, and the database
file is large and regenerable:

```
venv/
chroma_db/
data/
__pycache__/
.DS_Store
```

Then:

```bash
git init
git add .
git commit -m "RAG system: Q&A over course notes using local embeddings + Ollama"
git remote add origin <your-new-repo-url>
git push -u origin main
```

### Step 11: Write the README

Cover: what it does, the stack (Chroma + sentence-transformers + Ollama +
FastAPI), how to run it, and your Step 9 eval results with real numbers.

---

## What's intentionally left out (2 days isn't enough for everything)

These are genuine improvements, just not achievable in this window — list them
in your README under "Future Work" so it reads as a scoping decision, not a
gap you didn't notice:

- **Hybrid search** (combining keyword search with vector search) — improves
  retrieval quality, adds real complexity
- **A formal eval framework** (like RAGAS) instead of 5 manual questions
- **Re-ranking** retrieved chunks before generation
- **Streaming responses** instead of waiting for the full answer
- **Deployment** — you already know this part from your other project (Render
  or the Oracle Cloud path), just apply the same steps here when you have time
