"""IOB span utilities and exact-match span evaluation."""

from __future__ import annotations


def spans_from_labels(labels: list[str]) -> list[tuple[int, int, str]]:
    spans: list[tuple[int, int, str]] = []
    start = None
    etype = None
    for i, lab in enumerate(labels):
        if lab.startswith("B-"):
            if etype is not None:
                spans.append((start, i, etype))
            start = i
            etype = lab[2:]
        elif lab.startswith("I-") and etype == lab[2:]:
            continue
        elif lab.startswith("I-"):
            if etype is not None:
                spans.append((start, i, etype))
            start = i
            etype = lab[2:]
        else:
            if etype is not None:
                spans.append((start, i, etype))
            start = None
            etype = None
    if etype is not None:
        spans.append((start, len(labels), etype))
    return spans


def repair_iob(labels: list[str]) -> list[str]:
    fixed = []
    prev = "O"
    for lab in labels:
        if lab.startswith("I-"):
            if prev == "B-" + lab[2:] or prev == "I-" + lab[2:]:
                fixed.append(lab)
            else:
                fixed.append("B-" + lab[2:])
        else:
            fixed.append(lab)
        prev = fixed[-1]
    return fixed


def prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "support": tp + fn}


def summarise_spans(gold_batch, pred_batch) -> dict:
    per: dict[str, dict[str, int]] = {}
    totals = {"tp": 0, "fp": 0, "fn": 0}
    for gold, pred in zip(gold_batch, pred_batch):
        types = sorted({s[2] for s in gold} | {s[2] for s in pred})
        g_set, p_set = set(gold), set(pred)
        for t in types:
            g = {s for s in g_set if s[2] == t}
            p = {s for s in p_set if s[2] == t}
            slot = per.setdefault(t, {"tp": 0, "fp": 0, "fn": 0})
            tp, fp, fn = len(g & p), len(p - g), len(g - p)
            slot["tp"] += tp
            slot["fp"] += fp
            slot["fn"] += fn
            totals["tp"] += tp
            totals["fp"] += fp
            totals["fn"] += fn
    by_type = {t: prf(**c) for t, c in sorted(per.items())}
    micro = prf(**totals)
    if by_type:
        macro_p = sum(v["precision"] for v in by_type.values()) / len(by_type)
        macro_r = sum(v["recall"] for v in by_type.values()) / len(by_type)
        macro_f1 = sum(v["f1"] for v in by_type.values()) / len(by_type)
    else:
        macro_p = macro_r = macro_f1 = 0.0
    return {
        "per_type": by_type,
        "micro": micro,
        "macro": {"precision": macro_p, "recall": macro_r, "f1": macro_f1},
    }
