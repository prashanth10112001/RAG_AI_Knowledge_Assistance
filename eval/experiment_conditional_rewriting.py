import json
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent

SIMILARITY_THRESHOLD = 0.65

REWRITE_THRESHOLDS = [0.65, 0.67, 0.70, 0.72, 0.74, 0.75, 0.77, 0.80]


def evaluate_strategy(dataset, rewrite_threshold):

    results = []

    for item in dataset:
        original = item["original"]
        rewritten = item["rewrite_v2"]

        selected = original

        rewrite_attempted = original["top_score"] < rewrite_threshold

        rewrite_selected = False

        latency_ms = original["latency_ms"]

        if rewrite_attempted:
            latency_ms += rewritten["rewrite_latency_ms"]

            if rewritten["query"] != original["query"]:
                latency_ms += rewritten["latency_ms"]

                # Keep original results if rewriting
                # produces a lower similarity score.
                if (
                    rewritten["top_score"] > original["top_score"]
                    and rewritten["top_score"] >= SIMILARITY_THRESHOLD
                ):
                    selected = rewritten
                    rewrite_selected = True

        results.append(
            {
                "id": item["id"],
                "answerable": item["answerable"],
                "rewrite_attempted": rewrite_attempted,
                "rewrite_selected": rewrite_selected,
                "first_correct_rank": (selected["first_correct_rank"]),
                "reciprocal_rank": (selected["reciprocal_rank"]),
                "guardrail_passed": (selected["top_score"] >= SIMILARITY_THRESHOLD),
                "projected_latency_ms": latency_ms,
            }
        )

    answerable = [r for r in results if r["answerable"]]

    hits = {}

    for k in [1, 3, 5]:
        hits[k] = sum(
            r["first_correct_rank"] is not None and r["first_correct_rank"] <= k
            for r in answerable
        )

    return {
        "rewrite_threshold": rewrite_threshold,
        "rewrite_calls": sum(r["rewrite_attempted"] for r in results),
        "rewrites_selected": sum(r["rewrite_selected"] for r in results),
        "hit_rate_at_1": hits[1] / len(answerable),
        "hit_rate_at_3": hits[3] / len(answerable),
        "hit_rate_at_5": hits[5] / len(answerable),
        "mrr_at_5": (sum(r["reciprocal_rank"] for r in answerable) / len(answerable)),
        "false_negatives": sum(not r["guardrail_passed"] for r in answerable),
        "false_positives": sum(
            r["guardrail_passed"] for r in results if not r["answerable"]
        ),
        "projected_average_latency_ms": (
            sum(r["projected_latency_ms"] for r in results) / len(results)
        ),
        "question_results": results,
    }


if __name__ == "__main__":
    input_path = EVAL_DIR / "results" / "query_rewriting_results_v2.json"

    with input_path.open(encoding="utf-8") as file:
        data = json.load(file)

    dataset = data["question_results"]

    all_results = []

    print("\n--- Conditional Rewriting Evaluation ---")

    for threshold in REWRITE_THRESHOLDS:
        metrics = evaluate_strategy(dataset, threshold)

        all_results.append(metrics)

        print(f"\nRewrite threshold: {threshold:.2f}")
        print(f"Rewrite calls: {metrics['rewrite_calls']}")
        print(f"Selected rewrites: {metrics['rewrites_selected']}")
        print(f"Hit@1: {metrics['hit_rate_at_1']:.2%}")
        print(f"Hit@3: {metrics['hit_rate_at_3']:.2%}")
        print(f"MRR@5: {metrics['mrr_at_5']:.4f}")
        print("False negatives:", metrics["false_negatives"])
        print("False positives:", metrics["false_positives"])

        print(f"Projected latency: {metrics['projected_average_latency_ms']:.2f} ms")

    results_path = EVAL_DIR / "results" / "conditional_rewriting_results.json"

    with results_path.open("w", encoding="utf-8") as file:
        json.dump(all_results, file, indent=4)

    print("\nResults saved:", results_path)
