from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import json


def extract_pages_from_pdf(pdf_path):
    reader = PdfReader(pdf_path)

    pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text()

        if page_text:
            pages.append({
                "text": page_text,
                "page": page_number
            })

    return pages


def split_text_into_chunks(
    text,
    chunk_size=1000,
    overlap=200
):
    chunks = []

    start = 0

    while start < len(text):

        end = start + chunk_size

        chunk = text[start:end]

        if chunk.strip():
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


if __name__ == "__main__":

    pdf_files = [
        "data/rag_paper.pdf",
        "data/transformer_paper.pdf",
        "data/bert_paper.pdf"
    ]

    all_chunks = []
    metadata = []

    for pdf_file in pdf_files:

        pages = extract_pages_from_pdf(pdf_file)

        print("=" * 60)
        print("FILE:", pdf_file)
        print("Number of pages:", len(pages))

        for page_data in pages:

            page_chunks = split_text_into_chunks(
                page_data["text"]
            )

            all_chunks.extend(page_chunks)

            for chunk in page_chunks:

                metadata.append({
                    "source": pdf_file,
                    "page": page_data["page"]
                })

    print("\nTotal chunks:", len(all_chunks))

    print("\nLoading embedding model...")

    model = SentenceTransformer(
        "all-MiniLM-L6-v2"
    )

    embeddings = model.encode(all_chunks)

    print("\nEmbeddings generated successfully!")
    print("Number of embeddings:", len(embeddings))
    print("Embedding dimensions:", embeddings.shape[1])

    embeddings = np.array(
        embeddings
    ).astype("float32")

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(dimension)

    index.add(embeddings)

    print("\nFAISS index created successfully!")
    print("Number of vectors:", index.ntotal)

    faiss.write_index(
        index,
        "vector_store/research_index.faiss"
    )

    with open(
        "vector_store/chunks.txt",
        "w",
        encoding="utf-8"
    ) as file:

        for chunk in all_chunks:
            file.write(
                chunk.replace("\n", " ") + "\n"
            )

    with open(
        "vector_store/metadata.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    print(
        "\nFAISS index, chunks, and metadata "
        "saved successfully!"
    )