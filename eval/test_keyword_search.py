import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT_DIR / "backend"))

from legacy.rag import (
    load_or_create_embeddings,
    build_keyword_index,
    keyword_search,
)


if __name__ == "__main__":
    document_path = ROOT_DIR / "backend" / "data" / "sample.pdf"

    chunks = load_or_create_embeddings(document_path)

    keyword_index = build_keyword_index(chunks)

    question = input("Enter your question: ").strip()

    results = keyword_search(question, chunks, keyword_index, top_k=3)

    for rank, chunk in enumerate(results, start=1):
        print(f"\nRank: {rank}")
        print(f"Page: {chunk['page']}")
        print(f"Chunk index: {chunk['chunk_index']}")
        print(f"BM25 score: {chunk['keyword_score']:.4f}")
        print(f"Text: {chunk['text']}")
