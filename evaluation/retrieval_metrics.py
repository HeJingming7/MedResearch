"""Binary relevance metrics; invalid or duplicated rankings are explicit errors."""
import math


def score(ranking, relevance):
    if (not isinstance(relevance, dict) or not relevance or
            any(not isinstance(k, str) or not k or type(v) is not int or v != 1
                for k, v in relevance.items())):
        raise ValueError("VALID_BINARY_POSITIVE_LABELS_REQUIRED")
    if (not isinstance(ranking, list) or any(not isinstance(x, str) or not x for x in ranking)
            or len(set(ranking)) != len(ranking)):
        raise ValueError("INVALID_OR_DUPLICATE_RANKING")
    metrics = {}
    for k in (1, 3, 5):
        hits = sum(item in relevance for item in ranking[:k])
        metrics[f"Recall@{k}"] = hits / len(relevance)
        metrics[f"Hit@{k}"] = float(hits > 0)
    metrics["MRR"] = next((1 / rank for rank, item in enumerate(ranking[:5], 1) if item in relevance), 0.0)
    dcg = sum(1 / math.log2(rank + 1) for rank, item in enumerate(ranking[:5], 1) if item in relevance)
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(5, len(relevance)) + 1))
    metrics["nDCG@5"] = dcg / ideal
    return metrics
