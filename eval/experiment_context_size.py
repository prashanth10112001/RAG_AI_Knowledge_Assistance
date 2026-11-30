import sys
import json
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT_DIR / "backend"))

from legacy.rag import build_prompt, generate_answer, validate_citations, REFUSAL_MESSAGE


def get_manual_score(prompt):

    while True:
        score = input(prompt).strip()

        if score in {"0", "1"}:
            return int(score)


def evaluate_context(item, top_k):

    question = item["question"]

    retrieved = item["hybrid_top_5"][:top_k]

    print("\n" + "=" * 60)

    print("Question ID:", item["id"])
    print("Question:", question)
    print("Expected:", item["gold_answer"])
    print("Top-K:", top_k)

    context_chars = sum(len(chunk["text"]) for chunk in retrieved)

    print("Context characters:", context_chars)

    prompt = build_prompt(question, retrieved)

    start = time.perf_counter()

    raw_answer = generate_answer(prompt)

    answer, sources = validate_citations(raw_answer, retrieved)

    latency_ms = (time.perf_counter() - start) * 1000

    refused = answer.strip() == REFUSAL_MESSAGE

    print("\nRaw LLM answer:")
    print(raw_answer)

    print("\nValidated answer:")
    print(answer)

    print("\nCited evidence:")

    for source in sources:
        print(f"\nCitation: [{source['citation']}] | Page: {source['page']}")

        print(source["text"])

    if refused:
        correct = 0
        faithful = None

    else:
        correct = get_manual_score("\nAnswer correct? (1/0): ")

        faithful = get_manual_score("All claims supported? (1/0): ")

    return {
        "id": item["id"],
        "question": question,
        "gold_answer": item["gold_answer"],
        "top_k": top_k,
        "context_chars": context_chars,
        "retrieved_chunks": retrieved,
        "raw_answer": raw_answer,
        "answer": answer,
        "sources": sources,
        "refused": refused,
        "correct": correct,
        "faithful": faithful,
        "citation_valid": (bool(sources) if not refused else None),
        "generation_latency_ms": latency_ms,
    }


if __name__ == "__main__":
    input_path = ROOT_DIR / "eval" / "results" / "false_refusal_debug.json"

    with input_path.open(encoding="utf-8") as file:
        dataset = json.load(file)

    results = []

    for top_k in [3, 5]:
        print("\n" + "=" * 60)
        print(f"Evaluating Top-K = {top_k}")
        print("=" * 60)

        for item in dataset:
            result = evaluate_context(item, top_k)

            results.append(result)

    summary = []

    for top_k in [3, 5]:
        group = [r for r in results if r["top_k"] == top_k]

        answered = [r for r in group if not r["refused"]]

        metrics = {
            "top_k": top_k,
            "total_questions": len(group),
            "correct_answers": sum(r["correct"] for r in group),
            "accuracy": (sum(r["correct"] for r in group) / len(group)),
            "false_refusals": sum(r["refused"] for r in group),
            "faithfulness": (
                sum(r["faithful"] for r in answered) / len(answered)
                if answered
                else None
            ),
            "average_context_chars": (
                sum(r["context_chars"] for r in group) / len(group)
            ),
            "average_generation_latency_ms": (
                sum(r["generation_latency_ms"] for r in group) / len(group)
            ),
        }

        summary.append(metrics)

        print(f"\n--- Top-K = {top_k} Results ---")

        for key, value in metrics.items():
            print(f"{key}: {value}")

    output = {"summary": summary, "question_results": results}

    results_path = ROOT_DIR / "eval" / "results" / "context_size_results.json"

    with results_path.open("w", encoding="utf-8") as file:
        json.dump(output, file, indent=4)

    print("\nResults saved:", results_path)
