"""Statistical evaluation and hypothesis testing for SafeBuild New vs Previous."""

from __future__ import annotations

import numpy as np
from scipy.stats import chi2, chi2_contingency
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score


def classification_scores(y_true, y_pred, labels: list[str]) -> dict:
    report = classification_report(
        y_true, y_pred, labels=labels, output_dict=True, zero_division=0
    )
    per = {}
    for lab in labels:
        row = report.get(lab, {})
        per[lab] = {
            "precision": float(row.get("precision", 0.0)),
            "recall": float(row.get("recall", 0.0)),
            "f1": float(row.get("f1-score", 0.0)),
            "support": int(row.get("support", 0)),
        }
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro": {
            "precision": float(report["macro avg"]["precision"]),
            "recall": float(report["macro avg"]["recall"]),
            "f1": float(report["macro avg"]["f1-score"]),
        },
        "weighted": {
            "precision": float(report["weighted avg"]["precision"]),
            "recall": float(report["weighted avg"]["recall"]),
            "f1": float(report["weighted avg"]["f1-score"]),
        },
        "per_class": per,
        "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "labels": labels,
    }


def mcnemar_test(y_true, pred_new, pred_old) -> dict:
    yt = np.asarray(y_true)
    ok_new = np.asarray(pred_new) == yt
    ok_old = np.asarray(pred_old) == yt
    n10 = int(np.sum(ok_new & ~ok_old))
    n01 = int(np.sum(~ok_new & ok_old))
    disagree = n10 + n01
    if disagree == 0:
        stat, p = 0.0, 1.0
    else:
        stat = (abs(n10 - n01) - 1) ** 2 / disagree
        p = float(chi2.sf(stat, 1))
    return {
        "new_right_old_wrong": n10,
        "new_wrong_old_right": n01,
        "statistic": float(stat),
        "p": p,
        "new_accuracy": float(np.mean(ok_new)),
        "old_accuracy": float(np.mean(ok_old)),
    }


def paired_bootstrap_f1(
    y_true, pred_new, pred_old, rounds: int, seed: int, average: str = "macro"
) -> dict:
    rng = np.random.default_rng(seed)
    yt = np.asarray(y_true)
    pn = np.asarray(pred_new)
    po = np.asarray(pred_old)
    n = len(yt)
    deltas = np.empty(rounds, dtype=float)
    for i in range(rounds):
        idx = rng.integers(0, n, n)
        f_new = float(f1_score(yt[idx], pn[idx], average=average, zero_division=0))
        f_old = float(f1_score(yt[idx], po[idx], average=average, zero_division=0))
        deltas[i] = f_new - f_old
    return {
        "average": average,
        "delta_mean": float(deltas.mean()),
        "ci95": [float(np.quantile(deltas, 0.025)), float(np.quantile(deltas, 0.975))],
        "p_one_sided": float(np.mean(deltas <= 0)),
        "rounds": rounds,
    }


def bootstrap_f1_ci(y_true, y_pred, rounds: int, seed: int, average: str = "macro") -> dict:
    rng = np.random.default_rng(seed)
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    n = len(yt)
    scores = np.empty(rounds, dtype=float)
    for i in range(rounds):
        idx = rng.integers(0, n, n)
        scores[i] = float(f1_score(yt[idx], yp[idx], average=average, zero_division=0))
    return {
        "mean": float(scores.mean()),
        "ci95": [float(np.quantile(scores, 0.025)), float(np.quantile(scores, 0.975))],
        "rounds": rounds,
    }
