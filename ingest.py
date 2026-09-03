import os
import glob
import json
import urllib.request
import re
from pathlib import Path
import pymupdf
import chromadb
import pytesseract
from PIL import Image
import io

DATA_DIR = "/Users/youssef_ramadan/Library/CloudStorage/OneDrive-AlexandriaUniversity/College Archive"

BASE_DIR = Path.home() / "Documents" / "RAG-System-Data"
BASE_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_PATH = str(BASE_DIR / "chroma_db")
ARCHIVE_LIST_CACHE = BASE_DIR / "archive_file_list.json"

CHUNK_SIZE = 600
CHUNK_OVERLAP = 100
EMBED_MODEL = "all-minilm"


def clean_text_for_embedding(text):
    # Remove control characters and non-printable unicode artifacts
    text = re.sub(r'[\x00-\x1f\x7f-\x9f]', '', text)
    # Collapse multiple spaces/newlines into clean single spaces
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def get_embedding(text):
    clean_prompt = clean_text_for_embedding(text)
    if len(clean_prompt) > 2000:
        clean_prompt = clean_prompt[:2000]

    req_data = {"model": EMBED_MODEL, "prompt": clean_prompt}
    req_obj = urllib.request.Request(
        "http://localhost:11434/api/embeddings",
        data=json.dumps(req_data).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req_obj) as response:
        body = json.loads(response.read().decode("utf-8"))
        return body["embedding"]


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

    # Built incrementally as we go — main.py reads this directly at startup
    # instead of re-querying every chunk's metadata from ChromaDB every time
    # it launches. At 730 chunks that query was fast enough not to notice;
    # at 99,000+ chunks it was adding real, visible startup delay.
    archive_map = {}

    chunk_id = 0
    for pdf_path in pdf_files:
        filename = os.path.basename(pdf_path)

        rel_path = os.path.relpath(pdf_path, DATA_DIR)
        parts = Path(rel_path).parts[:-1]

        if len(parts) >= 2:
            course_name = f"{parts[0]} - {parts[1]}"
        elif len(parts) == 1:
            course_name = parts[0]
        else:
            course_name = "Uncategorized"

        archive_map.setdefault(course_name, set()).add(filename)

        print(f"Processing {filename} (course: {course_name})...")
        try:
            doc = pymupdf.open(pdf_path)
            for page_num, page in enumerate(doc):
                page_text = page.get_text("text").strip()
                if len(page_text) < 20:
                    pix = page.get_pixmap(dpi=150)
                    img_data = pix.tobytes("png")
                    img = Image.open(io.BytesIO(img_data))
                    page_text = pytesseract.image_to_string(img).strip()

                page_text = page_text.encode('utf-8', 'ignore').decode('utf-8')

                chunks = chunk_text(page_text)
                for chunk in chunks:
                    if not chunk.strip():
                        continue
                    try:
                        embedding = get_embedding(chunk)
                        collection.add(
                            ids=[f"chunk_{chunk_id}_{filename}_p{page_num}"],
                            embeddings=[embedding],
                            documents=[chunk],
                            metadatas=[{"source": filename, "course": course_name}],
                        )
                        chunk_id += 1
                    except Exception as emb_err:
                        # Silently skip any lingering bad chunks to keep the pipeline moving
                        continue
            doc.close()
        except Exception as e:
            print(f"Error processing {filename}: {e}")

    # Write the cache main.py will read directly at startup
    serializable_map = {course: sorted(files) for course, files in archive_map.items()}
    with open(ARCHIVE_LIST_CACHE, "w") as f:
        json.dump(serializable_map, f, indent=2)
    print(f"Wrote archive listing cache to {ARCHIVE_LIST_CACHE}")

    print(f"Done. Indexed {chunk_id} chunks from {len(pdf_files)} files.")


if __name__ == "__main__":
    main()