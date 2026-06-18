import chromadb
from sentence_transformers import SentenceTransformer
import numpy as np

# Load ChromaDB
client = chromadb.PersistentClient(path="/home/ffx/projects/rag-example/data/vector_store")
collection = client.get_collection("pdf_documents")

# Load model
model = SentenceTransformer("all-MiniLM-L6-v2")
query = "AI-based passport photo system"
query_embedding = model.encode([query])[0]

# Query
results = collection.query(
    query_embeddings=[query_embedding.tolist()],
    n_results=5
)

distances = results['distances'][0]
for d in distances:
    print(f"distance: {d}, 1 - d: {1-d}, 1 - d/2: {1 - d/2}")
