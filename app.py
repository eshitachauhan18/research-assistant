
import os
import json

import faiss
import streamlit as st
from sentence_transformers import SentenceTransformer
from google import genai
from dotenv import load_dotenv


# ============================================================
# LOAD ENVIRONMENT VARIABLES
# ============================================================

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    st.error("GEMINI_API_KEY not found in .env file.")
    st.stop()


# ============================================================
# INITIALIZE GEMINI
# ============================================================

client = genai.Client(api_key=api_key)


# ============================================================
# LOAD FAISS INDEX
# ============================================================

index = faiss.read_index(
    "vector_store/research_index.faiss"
)


# ============================================================
# LOAD RESEARCH CHUNKS
# ============================================================

with open(
    "vector_store/chunks.txt",
    "r",
    encoding="utf-8"
) as file:

    chunks = [
        line.strip()
        for line in file.readlines()
    ]


# ============================================================
# LOAD METADATA
# ============================================================

with open(
    "vector_store/metadata.json",
    "r",
    encoding="utf-8"
) as file:

    metadata = json.load(file)


# ============================================================
# LOAD EMBEDDING MODEL
# ============================================================

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


# ============================================================
# RETRIEVAL FUNCTION
# ============================================================

def retrieve_chunks(query, top_k=3, max_distance=1.2):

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

        # Ignore results that are too far
        # from the user's question.
        if distance > max_distance:
            continue

        results.append({
            "chunk": chunks[index_number],
            "source": metadata[index_number]["source"],
            "page": metadata[index_number]["page"],
            "distance": float(distance)
        })

    return results


# ============================================================
# GEMINI ANSWER GENERATION
# ============================================================

def generate_answer(query, retrieved_chunks):

    if not retrieved_chunks:

        return (
            "I could not find enough information "
            "in the provided research papers."
        )

    context = "\n\n".join(
        result["chunk"]
        for result in retrieved_chunks
    )

    prompt = f"""
You are an AI research assistant
specialized in analyzing research papers.

Your task is to answer the user's question
using ONLY the research context provided below.

Rules:

1. Use only information supported by the
   provided research context.

2. Do not use your general knowledge to
   fill missing information.

3. Do not invent facts, results, numbers,
   citations, or conclusions.

4. If the research context does not contain
   enough information to answer the question,
   say exactly:

"I could not find enough information
in the provided research papers."

5. Give a clear and concise explanation.

Research context:
-------------------------
{context}
-------------------------

User question:
{query}

Answer:
"""

    response = client.models.generate_content(
        model="gemini-3.6-flash",
        contents=prompt
    )

    return response.text


# ============================================================
# STREAMLIT PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AI Research Assistant",
    page_icon="📚",
    layout="wide"
)


# ============================================================
# HEADER
# ============================================================

st.title("📚 AI Research Assistant")

st.write(
    "Ask questions about the research papers "
    "in the knowledge base."
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.header("📖 Research Library")

    st.write("Available papers:")

    st.write(
        "📄 RAG — Knowledge-Intensive NLP"
    )

    st.write(
        "📄 Attention Is All You Need"
    )

    st.write(
        "📄 BERT — Language Understanding"
    )

    st.divider()

    st.write(
        "The assistant retrieves relevant "
        "research passages before generating "
        "an answer."
    )

    st.divider()

    if st.button(
        "🗑️ Clear Chat",
        use_container_width=True
    ):

        st.session_state.messages = []

        st.rerun()


# ============================================================
# CHAT HISTORY
# ============================================================

if "messages" not in st.session_state:

    st.session_state.messages = []


# Display previous messages

for message in st.session_state.messages:

    with st.chat_message(
        message["role"]
    ):

        st.write(
            message["content"]
        )


# ============================================================
# CHAT INPUT
# ============================================================

query = st.chat_input(
    "Ask a question about the research papers..."
)


# ============================================================
# PROCESS USER QUESTION
# ============================================================

if query:

    # Display user message

    with st.chat_message("user"):

        st.write(query)

    st.session_state.messages.append({
        "role": "user",
        "content": query
    })


    # Generate assistant response

    with st.chat_message("assistant"):

        with st.spinner(
            "Searching research papers..."
        ):

            retrieved_chunks = retrieve_chunks(
                query
            )

            answer = generate_answer(
                query,
                retrieved_chunks
            )


        # Display answer

        st.markdown("### Answer")

        st.write(answer)


        # ====================================================
        # SOURCES
        # ====================================================

        if retrieved_chunks:

            st.markdown("### 📚 Sources")

            sources = []

            for result in retrieved_chunks:

                source_info = (
                    f"{result['source']} "
                    f"(Page {result['page']})"
                )

                if source_info not in sources:

                    sources.append(
                        source_info
                    )

            for source in sources:

                st.write(
                    f"📄 {source}"
                )


            # ================================================
            # RETRIEVED EVIDENCE
            # ================================================

            st.markdown(
                "### 🔎 Retrieved Evidence"
            )

            for i, result in enumerate(
                retrieved_chunks,
                start=1
            ):

                with st.expander(
                    f"Evidence {i} — "
                    f"{result['source']} "
                    f"(Page {result['page']})"
                ):

                    st.write(
                        result["chunk"]
                    )

                    st.caption(
                        f"FAISS distance: "
                        f"{result['distance']:.4f}"
                    )


    # Save assistant response

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })
