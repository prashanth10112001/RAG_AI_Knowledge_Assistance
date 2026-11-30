import json

from pathlib import Path
from datetime import datetime, timezone


ROOT_DIR = Path(__file__).resolve().parent.parent

RESULT_PATH = ROOT_DIR / "eval" / "results" / "final_modular.json"


MANUAL_REVIEWS = {
    "q001": (
        True,
        True,
        "Correct encoder layer count. Both citations "
        "directly support six identical layers.",
    ),
    "q002": (
        True,
        True,
        "Correct model dimension of 512. Both citations support the answer.",
    ),
    "q003": (True, True, "Correct English-to-German BLEU score of 28.4."),
    "q004": (
        True,
        True,
        "Correct BLEU scores. Citation 3 provides "
        "table context; citation 5 contains the values.",
    ),
    "q005": (
        True,
        True,
        "Correct attention-based architecture explanation. "
        "Citation 5 provides partial contextual support.",
    ),
    "q006": (True, True, "Correct multi-head attention over encoder output."),
    "q007": (
        True,
        True,
        "Correct training duration and GPU count. "
        "Overlapping citations; citation 4 directly "
        "establishes the duration.",
    ),
    "q008": (True, None, "Correct generation-stage refusal for GPT-4 architecture."),
    "q009": (True, None, "Correct retrieval-stage refusal for unrelated question."),
    "q010": (
        True,
        None,
        "Correct retrieval refusal. Rewrite remained below the similarity threshold.",
    ),
    "q011": (
        False,
        None,
        "Known false refusal. Gold page retrieved, "
        "but answer-bearing encoder chunks absent from "
        "final context. Rewriting skipped because "
        "original similarity exceeded rewrite threshold.",
    ),
    "q012": (True, True, "Correct representation dimension of 512."),
    "q013": (
        True,
        True,
        "Correct attention-based explanation for avoiding recurrent connections.",
    ),
    "q014": (
        True,
        True,
        "Correct encoder-decoder attention explanation. "
        "Both citations support the claims. "
        "Page 5 should be considered for future gold annotations.",
    ),
    "q015": (
        True,
        True,
        "Correct model dimension after accepted rewrite. "
        "Recovered from HTTP 429 with reported 10.14-second "
        "retry delay.",
    ),
    "q016": (
        True,
        True,
        "Correct hardware: eight NVIDIA P100 GPUs. "
        "Page 7 directly supports the answer and should "
        "be considered for future gold annotations.",
    ),
    "q017": (
        True,
        None,
        "Correct retrieval refusal. Rewritten similarity "
        "remained below minimum threshold.",
    ),
    "q018": (
        True,
        None,
        "Correct generation refusal. Retrieved context "
        "contains computational cost but not USD cost.",
    ),
}


def main():

    with RESULT_PATH.open("r", encoding="utf-8") as file:
        report = json.load(file)

    results = report["results"]

    summary = report["summary"]

    assert len(results) == 18

    assert len(MANUAL_REVIEWS) == 18

    assert {result["id"] for result in results} == set(MANUAL_REVIEWS)

    # Ensure these review labels are applied only
    # to the evaluation run that was actually reviewed.

    assert report["evaluated_at"] == ("2026-11-30T09:06:23.173543+00:00"), (
        "Evaluation run differs from reviewed results"
    )

    print("Applying manual evaluation reviews")

    for result in results:
        question_id = result["id"]

        correct, faithful, notes = MANUAL_REVIEWS[question_id]

        if result["refused"]:
            assert faithful is None

            assert correct == (not result["answerable"])

        else:
            assert faithful is not None

        result["answer_correct"] = correct

        result["faithful"] = faithful

        result["review_notes"] = notes

        print(f"{question_id} | Correct: {correct} | Faithful: {faithful}")

    answerable = [result for result in results if result["answerable"]]

    answered = [result for result in results if not result["refused"]]

    correct_answerable = sum(result["answer_correct"] for result in answerable)

    correct_overall = sum(result["answer_correct"] for result in results)

    faithful_answers = sum(result["faithful"] is True for result in answered)

    summary["answerable_correct_count"] = correct_answerable

    summary["overall_correct_count"] = correct_overall

    summary["faithful_answers"] = faithful_answers

    summary["faithfulness_evaluated"] = len(answered)

    summary["answerable_correctness"] = correct_answerable / len(answerable)

    summary["overall_correctness"] = correct_overall / len(results)

    summary["faithfulness"] = faithful_answers / len(answered) if answered else None

    summary["manual_reviews_pending"] = sum(
        result["answer_correct"] is None for result in results
    )

    # Preserve measured latency metrics.
    # Add retry diagnostics separately.

    retry_delay_ms = 10140.0

    retry_case = next(result for result in results if result["id"] == "q015")

    total_latency_ms = sum(result["latency_ms"] for result in results)

    report["latency_diagnostics"] = {
        "retry_question_id": "q015",
        "observed_http_status": 429,
        "reported_retry_delay_ms": retry_delay_ms,
        "retry_case_latency_ms": (retry_case["latency_ms"]),
        "average_excluding_reported_retry_sleep_ms": (
            (total_latency_ms - retry_delay_ms) / len(results)
        ),
        "average_excluding_retry_case_ms": (
            (total_latency_ms - retry_case["latency_ms"]) / (len(results) - 1)
        ),
        "note": (
            "Diagnostic measurements only. Official measured latency includes retries."
        ),
    }

    report["manual_review"] = {
        "reviewed_at": datetime.now(timezone.utc).isoformat(),
        "method": (
            "Assistant-assisted manual review of gold answers and cited evidence"
        ),
        "questions_reviewed": len(results),
        "faithfulness_definition": (
            "All material factual claims are collectively supported by cited passages."
        ),
        "citation_precision_note": (
            "Some citations provide partial or "
            "redundant evidence. Individual citation "
            "precision is not scored numerically."
        ),
        "known_failure": "q011",
        "dataset_limitation": (
            "Single-document development evaluation set. "
            "Gold page matches do not guarantee "
            "answer-bearing chunk retrieval."
        ),
        "regression_verdict": (
            "Functional regression passed. "
            "Average latency target not met in this "
            "run due primarily to provider retry delay."
        ),
    }

    assert correct_answerable == 12

    assert correct_overall == 17

    assert faithful_answers == 12

    assert summary["manual_reviews_pending"] == 0

    # Write through a temporary file to avoid
    # partially overwriting the existing report.

    temporary_path = RESULT_PATH.with_suffix(".json.tmp")

    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False, allow_nan=False)

    temporary_path.replace(RESULT_PATH)

    print("\n" + "=" * 60)

    print("FINAL MODULAR RAG EVALUATION")

    print(
        f"Answerable correctness: "
        f"{correct_answerable}/{len(answerable)} "
        f"({summary['answerable_correctness']:.2%})"
    )

    print(
        f"Overall correctness: "
        f"{correct_overall}/{len(results)} "
        f"({summary['overall_correctness']:.2%})"
    )

    print(
        f"Answer-level faithfulness: "
        f"{faithful_answers}/{len(answered)} "
        f"({summary['faithfulness']:.2%})"
    )

    print("Correct refusal rate:", f"{summary['correct_refusal_rate']:.2%}")

    print("False refusal rate:", f"{summary['false_refusal_rate']:.2%}")

    print("Manual reviews pending:", summary["manual_reviews_pending"])

    print(f"Observed average latency: {summary['average_latency_ms']:.2f} ms")

    print(
        f"Retry-sleep-adjusted average: "
        f"{report['latency_diagnostics']['average_excluding_reported_retry_sleep_ms']:.2f} ms"
    )

    print(
        f"Average excluding q015: "
        f"{report['latency_diagnostics']['average_excluding_retry_case_ms']:.2f} ms"
    )

    print("\nResults updated:", RESULT_PATH)

    print("FUNCTIONAL REGRESSION: PASSED")

    print("MANUAL EVALUATION COMPLETED")


if __name__ == "__main__":
    main()
