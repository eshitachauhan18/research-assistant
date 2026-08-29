import os
import json

import faiss
from sentence_transformers import SentenceTransformer
from google import genai
from dotenv import load_dotenv


# Load environment variables
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found in .env file")


# Initialize Gemini
client = genai.Client(api_key=api_key)


# Load FAISS index
index = faiss.read_index(
    "vector_store/research_index.faiss"
)


# Load chunks
with open(
    "vector_store/chunks.txt",
    "r",
    encoding="utf-8"
) as file:

    chunks = [
        line.strip()
        for line in file.readlines()
    ]


# Load metadata
with open(
    "vector_store/metadata.json",
    "r",
    encoding="utf-8"
) as file:

    metadata = json.load(file)


# Load embedding model
embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


def retrieve_chunks(query, top_k=3):

    query_embedding = embedding_model.encode(
        [query]
    )

    distances, indices = index.search(
        query_embedding,
        top_k
    )

    results = []

    for distance, index_number in zip(
        distances[0],
        indices[0]
    ):

        results.append({
            "chunk": chunks[index_number],
            "source": metadata[index_number]["source"],
            "page": metadata[index_number]["page"],
            "distance": distance
        })

    return results


def generate_answer(query, retrieved_chunks):

    context = "\n\n".join(
        result["chunk"]
        for result in retrieved_chunks
    )

    prompt = f"""
You are an AI research assistant.

Answer the user's question using ONLY
the research context provided below.

If the answer cannot be found in the
context, say:

"I could not find enough information
in the provided research papers."

Do not invent facts.

Research context:
----------------
{context}
----------------

User question:
{query}

Give a clear and concise answer.
"""

    response = client.models.generate_content(
        model="gemini-3.6-flash",
        contents=prompt
    )

    return response.text


if __name__ == "__main__":

    query = input(
        "\nAsk a research question: "
    )

    retrieved_chunks = retrieve_chunks(query)

    answer = generate_answer(
        query,
        retrieved_chunks
    )

    print("\n" + "=" * 60)
    print("AI RESEARCH ASSISTANT")
    print("=" * 60)

    print("\nQuestion:")
    print(query)

    print("\nAnswer:")
    print(answer)

    print("\nSources:")

    sources = []

    for result in retrieved_chunks:

        source_info = (
            f"{result['source']} "
            f"(Page {result['page']})"
        )

        if source_info not in sources:
            sources.append(source_info)

    for source in sources:
        print(f"- {source}")