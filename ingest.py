import os
import glob
from pathlib import Path
import fitz  # PyMuPDF
import chromadb
from sentence_transformers import SentenceTransformer

DATA_DIR = "/Users/youssef_ramadan/My Files/College Archive"

BASE_DIR = Path.home() / "Documents" / "RAG-System-Data"
BASE_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_PATH = str(BASE_DIR / "chroma_db")

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50


def extract_text_from_pdf(path):
    # PyMuPDF preserves mathematical formatting much better than pypdf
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

    # Wipe the old, badly formatted database and start fresh
    try:
        client.delete_collection("course_notes")
        print("Cleared old database. Starting fresh ingestion...")
    except ValueError:
        pass  # Collection doesn't exist yet

    collection = client.create_collection("course_notes")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    pdf_pattern = os.path.join(DATA_DIR, "**/*.pdf")
    pdf_files = glob.glob(pdf_pattern, recursive=True)

    if not pdf_files:
        print(f"No PDFs found in {DATA_DIR} — add some files first.")
        return

    chunk_id = 0
    for pdf_path in pdf_files:
        filename = os.path.basename(pdf_path)
        print(f"Processing {filename}...")
        try:
            text = extract_text_from_pdf(pdf_path)
            chunks = chunk_text(text)
            for chunk in chunks:
                if not chunk.strip():
                    continue
                embedding = model.encode(chunk).tolist()
                collection.add(
                    ids=[f"chunk_{chunk_id}_{filename}"],
                    embeddings=[embedding],
                    documents=[chunk],
                    metadatas=[{"source": filename}],
                )
                chunk_id += 1
        except Exception as e:
            print(f"Error processing {filename}: {e}")

    print(f"Done. Indexed {chunk_id} chunks from {len(pdf_files)} files.")


if __name__ == "__main__":
    main()