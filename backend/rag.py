from pathlib import Path
import pymupdf

from langchain_text_splitters import RecursiveCharacterTextSplitter

import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv(Path(__file__).parent / ".env")

EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIMENSIONS = 768


def extract_text(file_path):
    pages = []

    with pymupdf.open(file_path) as document:
        for page_number, page in enumerate(document, start=1):
            text = page.get_text().strip()

            if text:
                pages.append(
                    {
                        "filename": Path(file_path).name,
                        "page": page_number,
                        "text": text,
                    }
                )

    if not pages:
        raise ValueError("No extractable text found in PDF")

    return pages


def chunk_documents(pages, chunk_size=800, chunk_overlap=100):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )

    chunks = []

    for page in pages:
        page_chunks = splitter.split_text(page["text"])

        for index, text in enumerate(page_chunks):
            chunks.append(
                {
                    "filename": page["filename"],
                    "page": page["page"],
                    "chunk_index": index,
                    "text": text,
                }
            )

    return chunks


def generate_embeddings(chunks, batch_size=20):

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    embeddings = []

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]

        texts = [chunk["text"] for chunk in batch]

        response = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=texts,
            config=types.EmbedContentConfig(
                task_type="RETRIEVAL_DOCUMENT",
                output_dimensionality=EMBEDDING_DIMENSIONS,
            ),
        )

        batch_embeddings = [embedding.values for embedding in response.embeddings]

        embeddings.extend(batch_embeddings)

        print(f"Embedded {len(embeddings)}/{len(chunks)} chunks")

    return embeddings


if __name__ == "__main__":
    file_path = Path(__file__).parent / "data" / "sample.pdf"

    pages = extract_text(file_path)
    chunks = chunk_documents(pages)
    embeddings = generate_embeddings(chunks)

    print("\nTotal extracted pages:", len(pages))
    print("Total chunks:", len(chunks))
    print("Total embeddings:", len(embeddings))
    print("Embedding dimensions:", len(embeddings[0]))
    print("Sample vector:", embeddings[0][:5])

    assert len(chunks) == len(embeddings)

    assert all(len(vector) == EMBEDDING_DIMENSIONS for vector in embeddings)

    print("Embedding verification successful")
