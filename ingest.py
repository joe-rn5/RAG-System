import os
import glob
import json
import urllib.request
from pathlib import Path
import fitz  # PyMuPDF
import chromadb

DATA_DIR = "/Users/youssef_ramadan/Library/CloudStorage/OneDrive-AlexandriaUniversity/College Archive"

BASE_DIR = Path.home() / "Documents" / "RAG-System-Data"
BASE_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_PATH = str(BASE_DIR / "chroma_db")

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
EMBED_MODEL = "all-minilm"  # run `ollama pull all-minilm` first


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


def extract_text_from_pdf(path):
    doc = fitz.open(path)
    text = ""
    for page in doc:
        text += page.get_text("text") + "\n"
    doc.close()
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
    client = chromadb.PersistentClient(path=CHROMA_PATH)

    try:
        client.delete_collection("course_notes")
        print("Cleared old database. Starting fresh ingestion...")
    except ValueError:
        pass

    collection = client.create_collection("course_notes")

    pdf_pattern = os.path.join(DATA_DIR, "**/*.pdf")
    pdf_files = glob.glob(pdf_pattern, recursive=True)

    if not pdf_files:
        print(f"No PDFs found in {DATA_DIR} — add some files first.")
        return

    chunk_id = 0
    for pdf_path in pdf_files:
        filename = os.path.basename(pdf_path)
        # Course = first two path segments (e.g. "TERM 6" + "Microprocessors Systems"),
        # ignoring any deeper sub-organization like "Lectures"/"Notes"/"Courses" so the
        # same course doesn't get fragmented into several fake "courses".
        rel_path = os.path.relpath(pdf_path, DATA_DIR)
        parts = Path(rel_path).parts[:-1]  # directory parts only, excluding the filename
        if len(parts) >= 2:
            course_name = f"{parts[0]} - {parts[1]}"
        elif len(parts) == 1:
            course_name = parts[0]
        else:
            course_name = "Uncategorized"
        print(f"Processing {filename} (course: {course_name})...")
        try:
            text = extract_text_from_pdf(pdf_path)
            chunks = chunk_text(text)
            for chunk in chunks:
                if not chunk.strip():
                    continue
                embedding = get_embedding(chunk)
                collection.add(
                    ids=[f"chunk_{chunk_id}_{filename}"],
                    embeddings=[embedding],
                    documents=[chunk],
                    metadatas=[{"source": filename, "course": course_name}],
                )
                chunk_id += 1
        except Exception as e:
            print(f"Error processing {filename}: {e}")

    print(f"Done. Indexed {chunk_id} chunks from {len(pdf_files)} files.")


if __name__ == "__main__":
    main()