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