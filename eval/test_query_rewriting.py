import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT_DIR / "backend"))

from legacy.rag import rewrite_query


if __name__ == "__main__":
    print("Query Rewriting Test")
    print("Type 'exit' to quit.")

    while True:
        question = input("\nEnter your question: ").strip()

        if question.lower() == "exit":
            break

        if not question:
            continue

        rewritten = rewrite_query(question)

        print("\nOriginal query:")
        print(question)

        print("\nRewritten query:")
        print(rewritten)

        print("\nQuery changed:", rewritten != question)
