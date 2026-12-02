import argparse
import hashlib
import json
import math

from pathlib import Path
from datetime import datetime, timezone
from tempfile import NamedTemporaryFile


ROOT_DIR = Path(__file__).resolve().parent.parent

RESULTS_DIR = ROOT_DIR / "eval" / "results"

BASELINE_PATH = RESULTS_DIR / "final_modular.json"

RESULT_PATH = RESULTS_DIR / "final_workspace_scoped.json"

REVIEW_PATH = RESULTS_DIR / "workspace_scoped_reviews.json"

EXPECTED_QUESTION_COUNT = 18

EXPECTED_EVALUATION = "workspace_scoped_postgresql_rag"


def load_json(path: Path):

    if not path.is_file():
        raise FileNotFoundError(f"Required file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def calculate_file_hash(path: Path):

    return hashlib.sha256(path.read_bytes()).hexdigest()


def calculate_review_fingerprint(report):

    # Bind reviews to the actual evaluation content.
    # Exclude fields modified by the review process.

    review_fields = {
        "answer_correct",
        "faithful",
        "review_notes",
    }

    results = [
        {key: value for key, value in result.items() if key not in review_fields}
        for result in report["results"]
    ]

    payload = {
        "evaluation": report["evaluation"],
        "evaluated_at": report["evaluated_at"],
        "results": results,
    }

    serialized = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )

    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def validate_report(report):

    if report.get("evaluation") != EXPECTED_EVALUATION:
        raise ValueError("Unexpected evaluation type")

    if report.get("baseline") != BASELINE_PATH.name:
        raise ValueError("Unexpected evaluation baseline")

    evaluated_at = report.get("evaluated_at")

    if not isinstance(evaluated_at, str):
        raise ValueError("Missing evaluation timestamp")

    evaluated_datetime = datetime.fromisoformat(evaluated_at)

    if evaluated_datetime.tzinfo is None:
        raise ValueError("Evaluation timestamp must include timezone information")

    results = report["results"]

    if len(results) != EXPECTED_QUESTION_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_QUESTION_COUNT} questions, received {len(results)}"
        )

    expected_ids = {
        f"q{number:03d}"
        for number in range(
            1,
            EXPECTED_QUESTION_COUNT + 1,
        )
    }

    actual_ids = {result["id"] for result in results}

    if actual_ids != expected_ids:
        raise ValueError("Evaluation question IDs do not match the expected dataset")

    if len(actual_ids) != len(results):
        raise ValueError("Duplicate evaluation question IDs")

    for result in results:
        question_id = result["id"]

        if type(result["answerable"]) is not bool:
            raise ValueError(f"Invalid answerable flag for {question_id}")

        if type(result["refused"]) is not bool:
            raise ValueError(f"Invalid refused flag for {question_id}")

        latency = result["latency_ms"]

        if (
            type(latency) not in (int, float)
            or not math.isfinite(latency)
            or latency < 0
        ):
            raise ValueError(f"Invalid latency for {question_id}")

    answerable_count = sum(result["answerable"] for result in results)

    if answerable_count != 13:
        raise ValueError("Expected 13 answerable and 5 unanswerable questions")

    print("Evaluation report validation: PASSED")


def write_json_atomically(path: Path, data):

    temporary_path = None

    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            suffix=".tmp",
            prefix=f"{path.stem}_",
            dir=path.parent,
            delete=False,
        ) as file:
            temporary_path = Path(file.name)

            json.dump(
                data,
                file,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )

            file.write("\n")

        temporary_path.replace(path)

    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def initialize_reviews(report):

    # Never overwrite completed or partially
    # completed manual reviews automatically.

    if REVIEW_PATH.exists():
        raise FileExistsError(
            f"Review file already exists: {REVIEW_PATH}. "
            "Preserve or rename the existing file "
            "before initializing another review."
        )

    reviews = {}

    for result in report["results"]:
        question_id = result["id"]

        if result["refused"]:
            # Refusal correctness is determined by
            # the dataset's answerability label.

            correct = not result["answerable"]

            faithful = None

            notes = ""

        else:
            # Generated answers require manual review.

            correct = None

            faithful = None

            notes = ""

        reviews[question_id] = {
            "correct": correct,
            "faithful": faithful,
            "notes": notes,
        }

    review_document = {
        "evaluation": report["evaluation"],
        "evaluated_at": report["evaluated_at"],
        "review_fingerprint": (calculate_review_fingerprint(report)),
        "method": (
            "Assistant-assisted manual review of gold answers and cited evidence"
        ),
        "reviews": reviews,
    }

    write_json_atomically(
        REVIEW_PATH,
        review_document,
    )

    print("\nReview template created:", REVIEW_PATH)

    print(
        "Complete the correctness, faithfulness "
        "and review notes before applying reviews."
    )

    print("Evaluation results were not modified.")


def validate_review_document(
    report,
    review_document,
):

    if review_document.get("evaluation") != report["evaluation"]:
        raise ValueError("Review evaluation type does not match")

    if review_document.get("evaluated_at") != report["evaluated_at"]:
        raise ValueError("Reviews belong to a different evaluation run")

    expected_fingerprint = calculate_review_fingerprint(report)

    if review_document.get("review_fingerprint") != expected_fingerprint:
        raise ValueError(
            "Evaluation content differs from the reviewed evaluation results"
        )

    reviews = review_document["reviews"]

    expected_ids = {result["id"] for result in report["results"]}

    if set(reviews) != expected_ids:
        raise ValueError(
            "Manual review question IDs do not match the evaluation report"
        )

    method = review_document.get("method")

    if not isinstance(method, str) or not method.strip():
        raise ValueError("Manual review method is required")

    print("Review timestamp validation: PASSED")

    print("Review fingerprint validation: PASSED")

    print("Review question coverage: PASSED")


def validate_individual_review(
    result,
    review,
):

    question_id = result["id"]

    required_fields = {
        "correct",
        "faithful",
        "notes",
    }

    if not required_fields.issubset(review):
        raise ValueError(f"Incomplete review for {question_id}")

    correct = review["correct"]

    faithful = review["faithful"]

    notes = review["notes"]

    if type(correct) is not bool:
        raise ValueError(f"Correctness review pending: {question_id}")

    if result["refused"]:
        if faithful is not None:
            raise ValueError(
                f"Refused answer must have null faithfulness: {question_id}"
            )

        expected_correct = not result["answerable"]

        if correct != expected_correct:
            raise ValueError(f"Refusal correctness mismatch: {question_id}")

    else:
        if type(faithful) is not bool:
            raise ValueError(f"Faithfulness review pending: {question_id}")

        # A generated answer to an unanswerable
        # question violates the refusal policy.

        if not result["answerable"] and correct:
            raise ValueError(
                f"Unanswerable question was marked "
                f"correct without refusal: {question_id}"
            )

    if not isinstance(notes, str) or not notes.strip():
        raise ValueError(f"Review notes missing: {question_id}")


def apply_manual_reviews(
    report,
    review_document,
):

    results = report["results"]

    reviews = review_document["reviews"]

    # Validate every review before modifying
    # any evaluation result.

    for result in results:
        validate_individual_review(
            result,
            reviews[result["id"]],
        )

    print("\nApplying manual evaluation reviews")

    for result in results:
        question_id = result["id"]

        review = reviews[question_id]

        result["answer_correct"] = review["correct"]

        result["faithful"] = review["faithful"]

        result["review_notes"] = review["notes"].strip()

        print(
            f"{question_id}"
            f" | Correct: {result['answer_correct']}"
            f" | Faithful: {result['faithful']}"
        )

    print("Manual review validation: PASSED")


def update_summary(report):

    results = report["results"]

    summary = report["summary"]

    answerable = [result for result in results if result["answerable"]]

    unanswerable = [result for result in results if not result["answerable"]]

    answered = [result for result in results if not result["refused"]]

    correct_answerable = sum(result["answer_correct"] is True for result in answerable)

    correct_overall = sum(result["answer_correct"] is True for result in results)

    faithful_answers = sum(result["faithful"] is True for result in answered)

    false_refusals = sum(result["refused"] for result in answerable)

    correct_refusals = sum(result["refused"] for result in unanswerable)

    unsupported_answers = sum(not result["refused"] for result in unanswerable)

    unfaithful_answers = sum(result["faithful"] is False for result in answered)

    summary["answerable_correct_count"] = correct_answerable

    summary["overall_correct_count"] = correct_overall

    summary["faithful_answers"] = faithful_answers

    summary["faithfulness_evaluated"] = len(answered)

    summary["answerable_correctness"] = correct_answerable / len(answerable)

    summary["overall_correctness"] = correct_overall / len(results)

    summary["faithfulness"] = faithful_answers / len(answered) if answered else None

    summary["correct_refusal_count"] = correct_refusals

    summary["correct_refusal_rate"] = correct_refusals / len(unanswerable)

    summary["false_refusal_count"] = false_refusals

    summary["false_refusal_rate"] = false_refusals / len(answerable)

    summary["unsupported_answer_count"] = unsupported_answers

    summary["unfaithful_answer_count"] = unfaithful_answers

    summary["manual_reviews_pending"] = sum(
        result["answer_correct"] is None
        or (not result["refused"] and result["faithful"] is None)
        for result in results
    )

    if summary["manual_reviews_pending"] != 0:
        raise ValueError("Manual evaluation is incomplete")

    print("Evaluation summary updated")


def update_review_metadata(
    report,
    review_document,
):

    results = report["results"]

    incorrect_questions = [
        result["id"] for result in results if result["answer_correct"] is False
    ]

    false_refusal_questions = [
        result["id"] for result in results if result["answerable"] and result["refused"]
    ]

    unsupported_answer_questions = [
        result["id"]
        for result in results
        if not result["answerable"] and not result["refused"]
    ]

    unfaithful_questions = [
        result["id"] for result in results if result["faithful"] is False
    ]

    report["manual_review"] = {
        "reviewed_at": (datetime.now(timezone.utc).isoformat()),
        "evaluated_at": report["evaluated_at"],
        "review_fingerprint": (review_document["review_fingerprint"]),
        "method": review_document["method"],
        "questions_reviewed": len(results),
        "faithfulness_definition": (
            "All material factual claims are collectively supported by cited passages."
        ),
        "citation_precision_note": (
            "Individual citation precision is not scored numerically."
        ),
        "incorrect_questions": incorrect_questions,
        "false_refusal_questions": (false_refusal_questions),
        "unsupported_answer_questions": (unsupported_answer_questions),
        "unfaithful_questions": unfaithful_questions,
        "dataset_limitation": (
            "Single-document development evaluation set. "
            "Gold page matches do not guarantee "
            "answer-bearing chunk retrieval."
        ),
        "regression_verdict": (
            "Pending baseline comparison and cross-workspace security verification."
        ),
    }


def print_review_summary(report):

    summary = report["summary"]

    results = report["results"]

    answerable_count = sum(result["answerable"] for result in results)

    print("\n" + "=" * 60)

    print("WORKSPACE-SCOPED RAG EVALUATION")

    print(
        f"Answerable correctness: "
        f"{summary['answerable_correct_count']}/"
        f"{answerable_count} "
        f"({summary['answerable_correctness']:.2%})"
    )

    print(
        f"Overall correctness: "
        f"{summary['overall_correct_count']}/"
        f"{len(results)} "
        f"({summary['overall_correctness']:.2%})"
    )

    if summary["faithfulness"] is not None:
        print(
            f"Answer-level faithfulness: "
            f"{summary['faithful_answers']}/"
            f"{summary['faithfulness_evaluated']} "
            f"({summary['faithfulness']:.2%})"
        )

    else:
        print("Answer-level faithfulness: N/A (no generated answers)")

    print(
        "Correct refusal rate:",
        f"{summary['correct_refusal_rate']:.2%}",
    )

    print(
        "False refusal rate:",
        f"{summary['false_refusal_rate']:.2%}",
    )

    print(
        "False refusals:",
        summary["false_refusal_count"],
    )

    print(
        "Unsupported answers:",
        summary["unsupported_answer_count"],
    )

    print(
        "Unfaithful answers:",
        summary["unfaithful_answer_count"],
    )

    print(
        "Manual reviews pending:",
        summary["manual_reviews_pending"],
    )

    print(f"Observed average latency: {summary['average_latency_ms']:.2f} ms")

    print(
        "Incorrect questions:",
        report["manual_review"]["incorrect_questions"],
    )

    print(
        "Regression verdict:",
        report["manual_review"]["regression_verdict"],
    )


def main():

    parser = argparse.ArgumentParser(
        description=("Review workspace-scoped RAG evaluation results")
    )

    parser.add_argument(
        "--initialize",
        action="store_true",
        help=("Generate an evaluation-specific manual review template"),
    )

    args = parser.parse_args()

    # Prevent accidental baseline modification.

    if RESULT_PATH.resolve() == BASELINE_PATH.resolve():
        raise ValueError("The historical baseline must not be modified")

    if REVIEW_PATH.resolve() in {
        BASELINE_PATH.resolve(),
        RESULT_PATH.resolve(),
    }:
        raise ValueError("Review file must have a separate path")

    baseline_hash_before = calculate_file_hash(BASELINE_PATH)

    report = load_json(RESULT_PATH)

    validate_report(report)

    print("Evaluation timestamp:", report["evaluated_at"])

    print("Evaluation report:", RESULT_PATH)

    if args.initialize:
        initialize_reviews(report)

        if calculate_file_hash(BASELINE_PATH) != baseline_hash_before:
            raise RuntimeError("Historical baseline changed")

        print("Historical baseline preserved: VERIFIED")

        return

    review_document = load_json(REVIEW_PATH)

    validate_review_document(
        report,
        review_document,
    )

    apply_manual_reviews(
        report,
        review_document,
    )

    update_summary(report)

    update_review_metadata(
        report,
        review_document,
    )

    # Preserve all measured latency and retrieval
    # metrics. Do not fabricate retry diagnostics
    # or reuse historical retry observations.

    write_json_atomically(
        RESULT_PATH,
        report,
    )

    baseline_hash_after = calculate_file_hash(BASELINE_PATH)

    if baseline_hash_before != baseline_hash_after:
        raise RuntimeError("Historical baseline changed")

    print_review_summary(report)

    print("\nResults updated:", RESULT_PATH)

    print("Historical baseline preserved: VERIFIED")

    print("MANUAL EVALUATION COMPLETED")


if __name__ == "__main__":
    main()
