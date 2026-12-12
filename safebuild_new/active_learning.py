"""Improvement 3: Confidence-Aware Active Learning (PAL-TF sampling).

Confidence categories (proposed experimental thresholds):
    - High:   confidence >= T_high (0.85) -> Candidate for review and assisted acceptance
    - Medium: T_low <= confidence < T_high (0.60 - 0.84) -> Expert verification
    - Low:    confidence < T_low (0.60) -> Priority for expert annotation

Query acquisition combines least-confidence (1 - conf), normalized predictive
entropy H(y|x), and a rare-class priority bonus so rare relations (less,
not-part-of, greater, less-equal, equal) and low-confidence samples are
prioritized over simply adding high-confidence predictions.
"""

from __future__ import annotations

from collections import Counter

from safebuild_new.config import T_HIGH, T_LOW

RARE_RELATIONS = {"less", "not-part-of", "greater", "less-equal", "equal", "greater-equal"}


def confidence_category(confidence: float, t_high: float = T_HIGH, t_low: float = T_LOW) -> dict:
    if confidence >= t_high:
        return {
            "category": "High",
            "action": "Candidate for review and assisted acceptance",
            "range": f"{int(t_high * 100)}-100%",
        }
    if confidence >= t_low:
        return {
            "category": "Medium",
            "action": "Expert verification",
            "range": f"{int(t_low * 100)}-{int(t_high * 100) - 1}%",
        }
    return {
        "category": "Low",
        "action": "Priority for expert annotation",
        "range": f"Below {int(t_low * 100)}%",
    }


def bucket_counts(confidences: list[float], t_high: float = T_HIGH, t_low: float = T_LOW) -> dict[str, int]:
    counts = {"High": 0, "Medium": 0, "Low": 0}
    for c in confidences:
        counts[confidence_category(c, t_high, t_low)["category"]] += 1
    return counts


def acquisition_score(
    confidence: float,
    entropy: float,
    predicted_label: str | None = None,
    t_low: float = T_LOW,
) -> float:
    """Higher score = higher priority for expert annotation."""
    least_conf = 1.0 - max(0.0, min(1.0, confidence))
    rare_bonus = 0.25 if (predicted_label in RARE_RELATIONS) else 0.0
    low_bonus = 0.20 if confidence < t_low else 0.0
    return 0.50 * least_conf + 0.50 * entropy + rare_bonus + low_bonus


def select_uncertain_indices(
    confidences: list[float],
    entropies: list[float],
    k: int,
    predicted_labels: list[str] | None = None,
    t_low: float = T_LOW,
) -> list[int]:
    """Select top-K uncertain / low-confidence / rare-class samples from pool U."""
    n = len(confidences)
    if n == 0 or k <= 0:
        return []
    scored = []
    for i in range(n):
        pred = predicted_labels[i] if predicted_labels is not None else None
        s = acquisition_score(confidences[i], entropies[i], pred, t_low=t_low)
        scored.append((s, i))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [idx for _, idx in scored[: min(k, n)]]


def summarise_pool_round(
    round_num: int,
    train_size: int,
    pool_size: int,
    confidences: list[float],
    selected_count: int,
    val_metric: float,
    test_metric: float,
) -> dict:
    buckets = bucket_counts(confidences)
    return {
        "round": round_num,
        "train_size": train_size,
        "pool_size": pool_size,
        "selected_for_expert": selected_count,
        "confidence_buckets": buckets,
        "mean_pool_confidence": float(sum(confidences) / len(confidences)) if confidences else 0.0,
        "val_f1": float(val_metric),
        "test_f1": float(test_metric),
    }
