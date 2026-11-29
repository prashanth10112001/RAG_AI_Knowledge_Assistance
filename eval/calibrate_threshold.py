import json
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent


def calibrate_threshold(dataset, baseline):

    scores = {item["id"]: item["top_score"] for item in baseline["question_metrics"]}

    results = []

    for value in range(50, 81):
        threshold = value / 100

        tp = tn = fp = fn = 0

        for item in dataset:
            actual = item["answerable"]
            predicted = scores[item["id"]] >= threshold

            if actual and predicted:
                tp += 1
            elif not actual and not predicted:
                tn += 1
            elif not actual and predicted:
                fp += 1
            else:
                fn += 1

        accuracy = (tp + tn) / len(dataset)

        results.append(
            {
                "threshold": threshold,
                "accuracy": accuracy,
                "false_positives": fp,
                "false_negatives": fn,
                "llm_calls_skipped": tn + fn,
            }
        )

        print(
            f"Threshold: {threshold:.2f} | "
            f"Accuracy: {accuracy:.2%} | "
            f"FP: {fp} | FN: {fn}"
        )

    best_accuracy = max(r["accuracy"] for r in results)

    best_thresholds = [
        r["threshold"] for r in results if r["accuracy"] == best_accuracy
    ]

    recommended = round((min(best_thresholds) + max(best_thresholds)) / 2, 2)

    print("\n--- Calibration Results ---")
    print(f"Best accuracy: {best_accuracy:.2%}")
    print("Best thresholds:", best_thresholds)
    print("Recommended threshold:", recommended)


if __name__ == "__main__":
    with open(EVAL_DIR / "dataset.json", encoding="utf-8") as file:
        dataset = json.load(file)

    with open(EVAL_DIR / "results" / "baseline_v1.json", encoding="utf-8") as file:
        baseline = json.load(file)

    calibrate_threshold(dataset, baseline)
