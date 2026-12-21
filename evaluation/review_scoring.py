"""Source-separated offline scoring; no inference or external clients."""
from collections import Counter

LABELS = ("approved", "rejected", "needs_clarification")
SOURCES = ("live_model", "mock", "rule_baseline")


def score(dataset, predictions):
    if not isinstance(predictions, list) or not predictions:
        raise ValueError("Predictions must be a nonempty JSON array")
    cases = {c["case_id"]: c for c in dataset["cases"]}
    if len(cases) != len(dataset["cases"]):
        raise ValueError("Duplicate dataset case_id")
    indexed = {}
    for p in predictions:
        if not isinstance(p, dict) or not isinstance(p.get("case_id"), str):
            raise ValueError("Invalid prediction record or case_id")
        cid = p["case_id"]
        if cid not in cases:
            raise ValueError("Unknown prediction case_id: " + cid)
        if cid in indexed:
            raise ValueError("Duplicate prediction case_id: " + cid)
        if p.get("predicted_decision") not in (*LABELS, "abstain"):
            raise ValueError("Invalid predicted_decision: " + cid)
        if p.get("prediction_source") not in SOURCES:
            raise ValueError("Invalid prediction_source: " + cid)
        if any(k in p and not isinstance(p[k], str) for k in ("model", "version")):
            raise ValueError("model/version must be strings")
        indexed[cid] = p
    # A single report must describe one provenance/model/version, never a mixture.
    identities = {(p["prediction_source"], p.get("model"), p.get("version")) for p in predictions}
    if len(identities) != 1:
        raise ValueError("Mixed prediction sources or model versions; score separate files")
    missing = sorted(set(cases) - set(indexed))
    if missing:
        raise ValueError("Missing predictions: " + ", ".join(missing))
    source, model, version = next(iter(identities))
    eligible = []
    excluded = []
    for cid, c in cases.items():
        if c["eligible_for_accuracy"] is True and c["label_status"] == "deterministic_source_check":
            if c["expected_decision"] not in LABELS:
                raise ValueError("Invalid expected_decision")
            eligible.append(cid)
        else:
            excluded.append({"case_id": cid, "status": "NOT_EVALUATED", "reason": "Requires independent human annotation"})
    matrix = {label: {p: 0 for p in (*LABELS, "abstain")} for label in LABELS}
    for cid in eligible:
        matrix[cases[cid]["expected_decision"]][indexed[cid]["predicted_decision"]] += 1
    counts = {label: sum(matrix[label].values()) for label in LABELS}
    # Macro over supported gold classes only. A zero-support class is not measurable.
    macro_labels = [label for label in LABELS if counts[label]]
    per_class = {}
    for label in LABELS:
        tp = matrix[label][label]
        fp = sum(matrix[other][label] for other in LABELS if other != label)
        fn = counts[label] - tp  # includes abstentions
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        per_class[label] = {"support": counts[label], "predicted_count": tp + fp,
            "status": "EVALUATED" if counts[label] else "NOT_EVALUATED",
            "reason": None if counts[label] else "No eligible gold examples",
            "precision": precision if counts[label] else None,
            "recall": recall if counts[label] else None,
            "f1": (2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0) if counts[label] else None}
    n = len(eligible)
    metrics = {"accuracy": sum(matrix[k][k] for k in LABELS) / n if n else None}
    for metric in ("precision", "recall", "f1"):
        metrics["macro_" + metric] = sum(per_class[k][metric] for k in macro_labels) / len(macro_labels) if macro_labels else None
    return {"schema_version": 1, "dataset_id": dataset["dataset_id"],
        "prediction_source": source, "model": model, "version": version,
        "is_real_model_evaluation": source == "live_model",
        "provenance_verification": "Declared by input file; scorer cannot authenticate model execution",
        "scope": "Exploratory source-fidelity only; not medical ability. Two shared papers, zero expert labels.",
        "prediction_count": len(predictions), "scored_count": n, "not_evaluated": excluded,
        "metrics_status": "EVALUATED" if n else "NOT_EVALUATED",
        "metrics": metrics, "macro_labels": macro_labels, "per_class": per_class,
        "confusion_matrix": {"orientation": "rows=gold, columns=prediction", "values": matrix},
        "abstain_count": sum(matrix[k]["abstain"] for k in LABELS),
        "abstain_policy": "Explicit abstentions count as incorrect and false negatives; never drop them",
        "zero_division_policy": "Zero for undefined precision in supported classes; no-support classes excluded from macro"}
