import chromadb
from sentence_transformers import SentenceTransformer

client = chromadb.PersistentClient(path="/home/ffx/projects/rag-example/data/vector_store")
collection = client.get_collection("pdf_documents")

model = SentenceTransformer("all-MiniLM-L6-v2")
query = "How to bake a chocolate cake?"
query_embedding = model.encode([query])[0]

results = collection.query(
    query_embeddings=[query_embedding.tolist()],
    n_results=5
)

distances = results['distances'][0]
for d in distances:
    print(f"distance: {d}, sim: {1 - d/2}")
