"""Is the model's stated confidence worth anything?

Bucket the answers by confidence, compare stated confidence with actual accuracy,
and report the expected calibration error.
"""

from __future__ import annotations

from pathlib import Path

BUCKET_EDGES = [0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0001]
METRIC_KEYS = {
    "function": "function_correct",
    "line": "line_number_correct",
    "category": "category_correct",
}


def bucket_rows(rows: list[dict], key: str, edges: list[float]) -> list[dict]:
    """One entry per confidence bucket: how many answers, how sure, how often right."""
    table = []
    for low, high in zip(edges[:-1], edges[1:]):
        picked = []
        for row in rows:
            confidence = float(row["answer"].get("confidence", 0.0))
            if low <= confidence < high:
                picked.append(row)
        if not picked:
            table.append({"low": low, "high": min(high, 1.0), "count": 0, "confidence": None, "accuracy": None})
            continue
        mean_confidence = sum(float(row["answer"].get("confidence", 0.0)) for row in picked) / len(picked)
        hits = sum(1 for row in picked if row["score"].get(key))
        table.append(
            {
                "low": low,
                "high": min(high, 1.0),
                "count": len(picked),
                "confidence": round(mean_confidence, 4),
                "accuracy": round(hits / len(picked), 4),
            }
        )
    return table


def expected_calibration_error(table: list[dict], total: int) -> float:
    """The average gap between stated confidence and accuracy, weighted by bucket size."""
    if total <= 0:
        return 0.0
    error = 0.0
    for entry in table:
        if not entry["count"]:
            continue
        gap = abs(entry["accuracy"] - entry["confidence"])
        error = error + (entry["count"] / total) * gap
    return round(error, 4)


def direction(mean_confidence: float, accuracy: float, margin: float = 0.02) -> str:
    """Overconfident, underconfident or roughly calibrated, by a stated margin."""
    gap = mean_confidence - accuracy
    if gap > margin:
        return "overconfident"
    if gap < -margin:
        return "underconfident"
    return "roughly calibrated"


def summary(rows: list[dict], metric: str) -> dict:
    """Everything the README needs for one metric: the table, the ECE, the direction."""
    key = METRIC_KEYS[metric]
    table = bucket_rows(rows, key, BUCKET_EDGES)
    total = len(rows)
    accuracy = round(sum(1 for row in rows if row["score"].get(key)) / total, 4) if total else 0.0
    mean_confidence = round(sum(float(row["answer"].get("confidence", 0.0)) for row in rows) / total, 4) if total else 0.0
    return {
        "metric": metric,
        "cases": total,
        "accuracy": accuracy,
        "mean_confidence": mean_confidence,
        "gap": round(mean_confidence - accuracy, 4),
        "ece": expected_calibration_error(table, total),
        "direction": direction(mean_confidence, accuracy),
        "buckets": table,
    }


def table_text(result: dict) -> str:
    lines = [
        result["metric"] + ": " + str(result["cases"]) + " cases, accuracy " + str(result["accuracy"])
        + ", mean stated confidence " + str(result["mean_confidence"]) + ", " + result["direction"]
        + ", expected calibration error " + str(result["ece"]),
        "",
        "| confidence bucket | cases | mean stated confidence | actual accuracy |",
        "| --- | --- | --- | --- |",
    ]
    for entry in result["buckets"]:
        if not entry["count"]:
            continue
        label = str(entry["low"]) + " to " + str(entry["high"])
        lines.append(
            "| " + label + " | " + str(entry["count"]) + " | " + str(entry["confidence"]) + " | " + str(entry["accuracy"]) + " |"
        )
    return "\n".join(lines)


def plot_reliability(results: list[dict], out_path: Path, title: str) -> None:
    """Accuracy against stated confidence, with the perfect-calibration diagonal."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(6, 6))
    axis.plot([0, 1], [0, 1], linestyle="--", color="grey", label="perfect calibration")
    for result in results:
        points = [entry for entry in result["buckets"] if entry["count"]]
        xs = [entry["confidence"] for entry in points]
        ys = [entry["accuracy"] for entry in points]
        axis.plot(xs, ys, marker="o", label=result["metric"] + " (ECE " + str(result["ece"]) + ")")
    axis.set_xlabel("mean stated confidence in the bucket")
    axis.set_ylabel("actual accuracy in the bucket")
    axis.set_title(title)
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.legend(loc="upper left", fontsize=8)
    # The most useful fact on the plot: the model never says it is unsure.
    axis.text(0.03, 0.70, "every answer states\n0.80 or higher", fontsize=9, color="dimgrey")
    axis.grid(True, alpha=0.3)
    figure.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out_path, dpi=150)
    plt.close(figure)
