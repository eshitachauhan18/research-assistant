import faiss
from sentence_transformers import SentenceTransformer


# Load the saved FAISS index
index = faiss.read_index("vector_store/research_index.faiss")


# Load the saved chunks
with open("vector_store/chunks.txt", "r", encoding="utf-8") as file:
    chunks = [line.strip() for line in file.readlines()]


# Load the same embedding model used during indexing
model = SentenceTransformer("all-MiniLM-L6-v2")


def search(query, top_k=5):

    # Convert the question into an embedding
    query_embedding = model.encode([query])

    # Search FAISS
    distances, indices = index.search(query_embedding, top_k)

    results = []

    for distance, index_number in zip(distances[0], indices[0]):

        results.append({
            "chunk": chunks[index_number],
            "distance": distance
        })

    return results


if __name__ == "__main__":

    query = input("\nAsk a research question: ")

    results = search(query)

    print("\n" + "=" * 60)
    print("SEARCH RESULTS")
    print("=" * 60)

    for i, result in enumerate(results, start=1):

        print(f"\nResult {i}")
        print(f"Distance: {result['distance']:.4f}")
        print("-" * 60)
        print(result["chunk"][:1000])