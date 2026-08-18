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