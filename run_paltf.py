"""Execute the PAL-TF algorithm on CODE-ACCORD and compare with Previous SafeBuild.

Run from accord_update/:
    python -u run_paltf.py
"""

from __future__ import annotations

import csv
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from safebuild_new.active_learning import (  # noqa: E402
    bucket_counts,
    select_uncertain_indices,
    summarise_pool_round,
)
from safebuild_new.bert_ner import (  # noqa: E402
    BiLSTMCRFHead,
    encode_sentences_bert,
    load_bert_ner_backbone,
    predict_ner_head,
    train_ner_head,
)
from safebuild_new.bert_re import (  # noqa: E402
    BertRelationHead,
    encode_relation_pairs_bert,
    load_bert_re_backbone,
    predict_re_head,
    tag_span_pair,
    train_re_head,
)
from safebuild_new.config import (  # noqa: E402
    AL_K_NER,
    AL_K_RE,
    AL_ROUNDS,
    ALPHA,
    BOOTSTRAP_ROUNDS,
    DEFAULT_BERT_MODEL,
    ENTITY_LABELS,
    INIT_SEED_RATIO,
    PAPER_DOI,
    RANDOM_SEED,
    RELATION_LABELS,
    T_HIGH,
    T_LOW,
    VAL_RATIO,
    WEIGHT_DECAY,
)
from safebuild_new.plots import (  # noqa: E402
    active_learning_curve,
    ci_comparison_chart,
    confidence_buckets_chart,
    confusion_heatmap,
    grouped_bar,
    rule_validation_chart,
)
from safebuild_new.rule_validator import validate_rules  # noqa: E402
from safebuild_new.spans import spans_from_labels, summarise_spans  # noqa: E402
from safebuild_new.stats import (  # noqa: E402
    bootstrap_f1_ci,
    classification_scores,
    mcnemar_test,
    paired_bootstrap_f1,
)

DATA = ROOT / "data" / "code_accord"
PREV = ROOT / "previous_results" / "summary.json"
FIG = ROOT / "results" / "figures"
CKPT = ROOT / "checkpoints"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def load_entity_rows(path: Path) -> list[dict]:
    rows = []
    for row in load_csv(path):
        tokens = row["processed_content"].split(" ")
        labels = row["label"].split(" ")
        row["tokens"] = tokens
        row["labels"] = labels
        row["spans"] = spans_from_labels(labels)
        rows.append(row)
    return rows


def collapse_labels(rows: list[list[str]]) -> list[str]:
    return ["O" if lab == "O" else lab.split("-", 1)[1] for row in rows for lab in row]


def span_bootstrap(gold, pred, rounds: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    n = len(gold)
    micro, macro = np.empty(rounds), np.empty(rounds)
    for i in range(rounds):
        idx = rng.integers(0, n, n)
        s = summarise_spans([gold[j] for j in idx], [pred[j] for j in idx])
        micro[i], macro[i] = s["micro"]["f1"], s["macro"]["f1"]
    return {
        "micro_f1": {
            "mean": float(micro.mean()),
            "ci95": [float(np.quantile(micro, 0.025)), float(np.quantile(micro, 0.975))],
        },
        "macro_f1": {
            "mean": float(macro.mean()),
            "ci95": [float(np.quantile(macro, 0.025)), float(np.quantile(macro, 0.975))],
        },
    }


def paired_span_bootstrap(gold, pred_new, pred_old, rounds: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    n = len(gold)
    deltas = np.empty(rounds)
    for i in range(rounds):
        idx = rng.integers(0, n, n)
        g = [gold[j] for j in idx]
        f_new = summarise_spans(g, [pred_new[j] for j in idx])["micro"]["f1"]
        f_old = summarise_spans(g, [pred_old[j] for j in idx])["micro"]["f1"]
        deltas[i] = f_new - f_old
    return {
        "delta_mean": float(deltas.mean()),
        "ci95": [float(np.quantile(deltas, 0.025)), float(np.quantile(deltas, 0.975))],
        "p_one_sided": float(np.mean(deltas <= 0)),
        "rounds": rounds,
    }


def reproduce_previous_test_preds(train_ent, test_ent, train_rel, test_rel):
    prev_root = ROOT.parent / "accord_new"
    sys.path.insert(0, str(prev_root))
    from safebuild.modeling import (
        _as_int32_sparse,
        predict_ner,
        relation_documents,
        train_ner,
        train_relations,
    )

    ner_clf, ner_vec = train_ner([r["tokens"] for r in train_ent], [r["labels"] for r in train_ent])
    prev_ner_pred = predict_ner(ner_clf, ner_vec, [r["tokens"] for r in test_ent])
    rel_clf, rel_vec = train_relations(
        relation_documents([r["tagged_sentence"] for r in train_rel]),
        [r["relation_type"] for r in train_rel],
    )
    prev_rel_pred = list(
        rel_clf.predict(
            _as_int32_sparse(rel_vec.transform(relation_documents([r["tagged_sentence"] for r in test_rel])))
        )
    )
    return prev_ner_pred, prev_rel_pred


def main() -> None:
    t0 = time.time()
    set_seed(RANDOM_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"PAL-TF starting on device={device}, backbone={DEFAULT_BERT_MODEL}", flush=True)

    previous = json.loads(PREV.read_text(encoding="utf-8"))
    train_ent = load_entity_rows(DATA / "entities" / "train.csv")
    test_ent = load_entity_rows(DATA / "entities" / "test.csv")
    train_rel = load_csv(DATA / "relations" / "train.csv")
    test_rel = load_csv(DATA / "relations" / "test.csv")

    # Step 1: Split official train into Seed Training, Validation, and Unlabelled Pool U.
    rng = random.Random(RANDOM_SEED)
    ent_indices = list(range(len(train_ent)))
    rng.shuffle(ent_indices)
    n_val_ent = int(len(ent_indices) * VAL_RATIO)
    val_ent_idx = ent_indices[:n_val_ent]
    rem_ent = ent_indices[n_val_ent:]
    n_seed_ent = int(len(rem_ent) * INIT_SEED_RATIO)
    seed_ent_idx = rem_ent[:n_seed_ent]
    pool_ent_idx = rem_ent[n_seed_ent:]

    rel_indices = list(range(len(train_rel)))
    rng.shuffle(rel_indices)
    n_val_rel = int(len(rel_indices) * VAL_RATIO)
    val_rel_idx = rel_indices[:n_val_rel]
    rem_rel = rel_indices[n_val_rel:]
    n_seed_rel = int(len(rem_rel) * INIT_SEED_RATIO)
    seed_rel_idx = rem_rel[:n_seed_rel]
    pool_rel_idx = rem_rel[n_seed_rel:]

    # Load shared pretrained BERT backbone once
    bert, tokenizer = load_bert_ner_backbone(DEFAULT_BERT_MODEL, device)
    hidden_dim = bert.config.hidden_size

    # =====================================================================
    # IMPROVEMENT 1 + 3: Pretrained BERT + BiLSTM + CRF with PAL-TF AL
    # =====================================================================
    CKPT.mkdir(parents=True, exist_ok=True)
    ner_cache_path = CKPT / "ner_bert_cache.pt"
    if ner_cache_path.exists():
        cache = torch.load(ner_cache_path, weights_only=False)
        train_ent_embs, test_ent_embs = cache["train"], cache["test"]
        print("Loaded cached BERT NER embeddings.", flush=True)
    else:
        print("Encoding entity sentences with pretrained BERT...", flush=True)
        t_enc = time.time()
        train_ent_embs = encode_sentences_bert(bert, tokenizer, [r["tokens"] for r in train_ent], device)
        test_ent_embs = encode_sentences_bert(bert, tokenizer, [r["tokens"] for r in test_ent], device)
        torch.save({"train": train_ent_embs, "test": test_ent_embs}, ner_cache_path)
        print(f"Encoded {len(train_ent_embs) + len(test_ent_embs)} NER sentences in {time.time() - t_enc:.1f}s", flush=True)

    val_ent_embs = [train_ent_embs[i] for i in val_ent_idx]
    val_ent_gold = [train_ent[i]["spans"] for i in val_ent_idx]
    test_ent_gold = [r["spans"] for r in test_ent]

    ner_head = BiLSTMCRFHead(input_dim=hidden_dim).to(device)
    ner_opt = torch.optim.AdamW(ner_head.parameters(), lr=3e-3, weight_decay=WEIGHT_DECAY)

    cur_ner_idx = list(seed_ent_idx)
    cur_ner_pool = list(pool_ent_idx)
    ner_al_history = []

    train_ner_head(
        ner_head,
        [train_ent_embs[i] for i in cur_ner_idx],
        [train_ent[i]["labels"] for i in cur_ner_idx],
        epochs=6,
        device=device,
        batch_size=16,
        optimizer=ner_opt,
    )

    for rnd in range(AL_ROUNDS + 1):
        val_pred, _, _ = predict_ner_head(ner_head, val_ent_embs, device)
        val_f1 = summarise_spans(val_ent_gold, [spans_from_labels(p) for p in val_pred])["micro"]["f1"]
        test_pred, _, _ = predict_ner_head(ner_head, test_ent_embs, device)
        test_f1 = summarise_spans(test_ent_gold, [spans_from_labels(p) for p in test_pred])["micro"]["f1"]

        if cur_ner_pool:
            _, pool_confs, pool_ents = predict_ner_head(
                ner_head, [train_ent_embs[i] for i in cur_ner_pool], device
            )
        else:
            pool_confs, pool_ents = [], []

        selected = (
            select_uncertain_indices(pool_confs, pool_ents, AL_K_NER, t_low=T_LOW)
            if (rnd < AL_ROUNDS and cur_ner_pool)
            else []
        )
        ner_al_history.append(
            summarise_pool_round(rnd, len(cur_ner_idx), len(cur_ner_pool), pool_confs, len(selected), val_f1, test_f1)
        )
        print(
            f"[NER Round {rnd}] train={len(cur_ner_idx)} pool={len(cur_ner_pool)} "
            f"val_micro_f1={val_f1:.3f} test_micro_f1={test_f1:.3f}",
            flush=True,
        )

        if rnd < AL_ROUNDS and selected:
            sel_set = set(selected)
            cur_ner_idx.extend([cur_ner_pool[pos] for pos in selected])
            cur_ner_pool = [cur_ner_pool[pos] for pos in range(len(cur_ner_pool)) if pos not in sel_set]
            train_ner_head(
                ner_head,
                [train_ent_embs[i] for i in cur_ner_idx],
                [train_ent[i]["labels"] for i in cur_ner_idx],
                epochs=4,
                device=device,
                batch_size=16,
                optimizer=ner_opt,
            )

    ner_test_pred, ner_test_confs, _ = predict_ner_head(ner_head, test_ent_embs, device)
    ner_test_spans = [spans_from_labels(p) for p in ner_test_pred]
    ner_scores = summarise_spans(test_ent_gold, ner_test_spans)
    ner_boot = span_bootstrap(test_ent_gold, ner_test_spans, BOOTSTRAP_ROUNDS, RANDOM_SEED)
    type_labels = list(ENTITY_LABELS) + ["O"]
    ner_type_cm = classification_scores(
        collapse_labels([r["labels"] for r in test_ent]),
        collapse_labels(ner_test_pred),
        type_labels,
    )

    CKPT.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model_name": DEFAULT_BERT_MODEL, "input_dim": hidden_dim, "state_dict": ner_head.state_dict()},
        CKPT / "bert_ner.pt",
    )

    # =====================================================================
    # IMPROVEMENT 2 + 3: BERT Entity-Marker Pooling + Focal Loss + PAL-TF AL
    # =====================================================================
    re_cache_path = CKPT / "re_bert_cache.pt"
    if re_cache_path.exists():
        rcache = torch.load(re_cache_path, weights_only=False)
        train_rel_feats, test_rel_feats = rcache["train"], rcache["test"]
        print("Loaded cached BERT RE embeddings.", flush=True)
    else:
        print("Encoding relation pairs with pretrained BERT (deduplicated)...", flush=True)
        t_enc = time.time()
        all_rel_tagged = [r["tagged_sentence"] for r in train_rel] + [r["tagged_sentence"] for r in test_rel]
        all_rel_feats = encode_relation_pairs_bert(bert, tokenizer, all_rel_tagged, device)
        train_rel_feats = all_rel_feats[: len(train_rel)]
        test_rel_feats = all_rel_feats[len(train_rel) :]
        torch.save({"train": train_rel_feats, "test": test_rel_feats}, re_cache_path)
        print(f"Encoded {len(all_rel_tagged)} RE pairs in {time.time() - t_enc:.1f}s", flush=True)

    val_rel_feats = train_rel_feats[val_rel_idx]
    val_rel_y = [train_rel[i]["relation_type"] for i in val_rel_idx]
    test_rel_y = [r["relation_type"] for r in test_rel]

    re_head = BertRelationHead(input_dim=hidden_dim * 4, hidden_dim=hidden_dim).to(device)
    re_opt = torch.optim.AdamW(re_head.parameters(), lr=1.5e-3, weight_decay=WEIGHT_DECAY)

    cur_rel_idx = list(seed_rel_idx)
    cur_rel_pool = list(pool_rel_idx)
    re_al_history = []

    train_re_head(
        re_head,
        train_rel_feats[cur_rel_idx],
        [train_rel[i]["relation_type"] for i in cur_rel_idx],
        epochs=14,
        device=device,
        optimizer=re_opt,
    )

    for rnd in range(AL_ROUNDS + 1):
        val_pred, _, _ = predict_re_head(re_head, val_rel_feats, device)
        val_macro = classification_scores(val_rel_y, val_pred, list(RELATION_LABELS))["macro"]["f1"]
        test_pred, _, _ = predict_re_head(re_head, test_rel_feats, device)
        test_macro = classification_scores(test_rel_y, test_pred, list(RELATION_LABELS))["macro"]["f1"]

        if cur_rel_pool:
            pool_preds, pool_confs, pool_ents = predict_re_head(
                re_head, train_rel_feats[cur_rel_pool], device
            )
        else:
            pool_preds, pool_confs, pool_ents = [], [], []

        selected = (
            select_uncertain_indices(pool_confs, pool_ents, AL_K_RE, predicted_labels=pool_preds, t_low=T_LOW)
            if (rnd < AL_ROUNDS and cur_rel_pool)
            else []
        )
        re_al_history.append(
            summarise_pool_round(rnd, len(cur_rel_idx), len(cur_rel_pool), pool_confs, len(selected), val_macro, test_macro)
        )
        print(
            f"[RE  Round {rnd}] train={len(cur_rel_idx)} pool={len(cur_rel_pool)} "
            f"val_macro_f1={val_macro:.3f} test_macro_f1={test_macro:.3f}",
            flush=True,
        )

        if rnd < AL_ROUNDS and selected:
            sel_set = set(selected)
            cur_rel_idx.extend([cur_rel_pool[pos] for pos in selected])
            cur_rel_pool = [cur_rel_pool[pos] for pos in range(len(cur_rel_pool)) if pos not in sel_set]
            train_re_head(
                re_head,
                train_rel_feats[cur_rel_idx],
                [train_rel[i]["relation_type"] for i in cur_rel_idx],
                epochs=8,
                device=device,
                optimizer=re_opt,
            )

    re_test_pred, re_test_confs, _ = predict_re_head(re_head, test_rel_feats, device)
    re_scores = classification_scores(test_rel_y, re_test_pred, list(RELATION_LABELS))
    re_boot_macro = bootstrap_f1_ci(test_rel_y, re_test_pred, BOOTSTRAP_ROUNDS, RANDOM_SEED + 10, "macro")
    re_boot_weighted = bootstrap_f1_ci(test_rel_y, re_test_pred, BOOTSTRAP_ROUNDS, RANDOM_SEED + 11, "weighted")

    torch.save(
        {
            "model_name": DEFAULT_BERT_MODEL,
            "input_dim": hidden_dim * 4,
            "hidden_dim": hidden_dim,
            "state_dict": re_head.state_dict(),
        },
        CKPT / "bert_re.pt",
    )

    # =====================================================================
    # IMPROVEMENT 4: Hybrid Rule-Based Constraint Validation on Held-Out Set
    # =====================================================================
    print("Running Improvement 4 (Hybrid Rule Validation) on held-out sentences...", flush=True)
    check_pass = Counter()
    total_checked_rules = 0
    total_valid_rules = 0
    sample_validated = None

    for row, pred_labs in zip(test_ent[:50], ner_test_pred[:50]):
        spans = spans_from_labels(pred_labs)
        if len(spans) < 2:
            continue
        entities = [
            {"id": f"e{k+1}", "text": " ".join(row["tokens"][s:e]), "type": t, "start": s, "end": e}
            for k, (s, e, t) in enumerate(spans)
        ]
        pair_texts, pair_meta = [], []
        for i in range(len(spans)):
            for j in range(i + 1, len(spans)):
                pair_texts.append(tag_span_pair(row["tokens"], (spans[i][0], spans[i][1]), (spans[j][0], spans[j][1])))
                a, b = (spans[i], spans[j]) if spans[i][0] <= spans[j][0] else (spans[j], spans[i])
                pair_meta.append((a, b, f"e{i+1}", f"e{j+1}"))
        if not pair_texts:
            continue
        feats = encode_relation_pairs_bert(bert, tokenizer, pair_texts, device)
        p_rels, p_confs, _ = predict_re_head(re_head, feats, device)
        rels = [
            {
                "relation_type": r_lab,
                "score": r_conf,
                "source": sid,
                "target": tid,
                "head_text": " ".join(row["tokens"][a[0] : a[1]]),
                "tail_text": " ".join(row["tokens"][b[0] : b[1]]),
                "head_type": a[2],
                "tail_type": b[2],
            }
            for (a, b, sid, tid), r_lab, r_conf in zip(pair_meta, p_rels, p_confs)
        ]
        vres = validate_rules(
            row["content"],
            entities,
            rels,
            source_ref={"example_id": row["example_id"], "metadata": row["metadata"]},
        )
        for rec in vres["rules"]:
            total_checked_rules += 1
            if rec["valid"]:
                total_valid_rules += 1
            for cname, ok in rec["checks"].items():
                if ok:
                    check_pass[cname] += 1
        if sample_validated is None and vres["valid_rules"] >= 2:
            sample_validated = {
                "sentence": row["content"],
                "example_id": row["example_id"],
                "entities": entities,
                "validation": vres,
            }

    check_names = [
        "argument_existence",
        "type_compatibility",
        "numerical_units",
        "comparison_operands",
        "contradiction_free",
        "source_traceability",
    ]
    check_rates = {c: (check_pass[c] / total_checked_rules if total_checked_rules else 1.0) for c in check_names}

    # =====================================================================
    # PAIRED HYPOTHESIS TESTING: SafeBuild New (PAL-TF) vs Previous SafeBuild
    # =====================================================================
    print("Computing paired statistical tests against Previous SafeBuild...", flush=True)
    prev_ner_pred, prev_rel_pred = reproduce_previous_test_preds(train_ent, test_ent, train_rel, test_rel)
    prev_ner_spans = [spans_from_labels(p) for p in prev_ner_pred]

    ner_paired_vs_prev = paired_span_bootstrap(
        test_ent_gold, ner_test_spans, prev_ner_spans, BOOTSTRAP_ROUNDS, RANDOM_SEED + 20
    )
    ner_mcnemar_vs_prev = mcnemar_test(
        [lab for r in test_ent for lab in r["labels"]],
        [lab for row in ner_test_pred for lab in row],
        [lab for row in prev_ner_pred for lab in row],
    )
    re_paired_macro_vs_prev = paired_bootstrap_f1(
        test_rel_y, re_test_pred, prev_rel_pred, BOOTSTRAP_ROUNDS, RANDOM_SEED + 21, "macro"
    )
    re_paired_weighted_vs_prev = paired_bootstrap_f1(
        test_rel_y, re_test_pred, prev_rel_pred, BOOTSTRAP_ROUNDS, RANDOM_SEED + 22, "weighted"
    )
    re_mcnemar_vs_prev = mcnemar_test(test_rel_y, re_test_pred, prev_rel_pred)

    hypotheses = [
        {
            "id": "H1",
            "name": "NER Span Micro-F1: BERT+BiLSTM+CRF (PAL-TF) vs Previous Logistic Regression",
            "null": "New BERT+BiLSTM+CRF exact-span micro-F1 <= Previous Logistic Regression micro-F1.",
            "test": "Paired Sentence Bootstrap (1,000 resamples, one-sided)",
            "delta": ner_paired_vs_prev["delta_mean"],
            "ci95": ner_paired_vs_prev["ci95"],
            "p": ner_paired_vs_prev["p_one_sided"],
            "reject": bool(ner_paired_vs_prev["p_one_sided"] < ALPHA),
        },
        {
            "id": "H2",
            "name": "NER Token Accuracy: BERT+BiLSTM+CRF (PAL-TF) vs Previous Logistic Regression",
            "null": "Token-level accuracy of BERT+BiLSTM+CRF equals Previous Logistic Regression.",
            "test": "McNemar Test (continuity corrected, two-sided)",
            "delta": ner_mcnemar_vs_prev["new_accuracy"] - ner_mcnemar_vs_prev["old_accuracy"],
            "statistic": ner_mcnemar_vs_prev["statistic"],
            "p": ner_mcnemar_vs_prev["p"],
            "reject": bool(ner_mcnemar_vs_prev["p"] < ALPHA),
        },
        {
            "id": "H3",
            "name": "Relation Macro-F1: BERT Entity-Marker+Focal (PAL-TF) vs Previous TF-IDF+LR",
            "null": "New BERT-RE macro-F1 <= Previous TF-IDF+LR macro-F1.",
            "test": "Paired Bootstrap (1,000 resamples, one-sided)",
            "delta": re_paired_macro_vs_prev["delta_mean"],
            "ci95": re_paired_macro_vs_prev["ci95"],
            "p": re_paired_macro_vs_prev["p_one_sided"],
            "reject": bool(re_paired_macro_vs_prev["p_one_sided"] < ALPHA),
        },
        {
            "id": "H4",
            "name": "Relation Weighted-F1: BERT Entity-Marker+Focal (PAL-TF) vs Previous TF-IDF+LR",
            "null": "New BERT-RE weighted-F1 <= Previous TF-IDF+LR weighted-F1.",
            "test": "Paired Bootstrap (1,000 resamples, one-sided)",
            "delta": re_paired_weighted_vs_prev["delta_mean"],
            "ci95": re_paired_weighted_vs_prev["ci95"],
            "p": re_paired_weighted_vs_prev["p_one_sided"],
            "reject": bool(re_paired_weighted_vs_prev["p_one_sided"] < ALPHA),
        },
        {
            "id": "H5",
            "name": "Relation Accuracy: BERT Entity-Marker+Focal (PAL-TF) vs Previous TF-IDF+LR",
            "null": "Relation accuracy of BERT-RE equals Previous TF-IDF+LR accuracy.",
            "test": "McNemar Test (continuity corrected, two-sided)",
            "delta": re_mcnemar_vs_prev["new_accuracy"] - re_mcnemar_vs_prev["old_accuracy"],
            "statistic": re_mcnemar_vs_prev["statistic"],
            "p": re_mcnemar_vs_prev["p"],
            "reject": bool(re_mcnemar_vs_prev["p"] < ALPHA),
        },
    ]

    # =====================================================================
    # GENERATE COMPARISON & BENCHMARK FIGURES
    # =====================================================================
    print("Generating comparison graphs...", flush=True)
    prev_ner = previous["ner"]["model"]
    prev_gaz = previous["ner"]["gazetteer"]
    prev_rel = previous["relation"]["model"]
    prev_maj = previous["relation"]["majority"]
    prev_kw = previous["relation"]["keyword"]

    grouped_bar(
        {
            "Gazetteer Baseline": {k: prev_gaz["per_type"][k]["f1"] for k in ENTITY_LABELS},
            "Previous SafeBuild (LR)": {k: prev_ner["per_type"][k]["f1"] for k in ENTITY_LABELS},
            "SafeBuild New (BERT+BiLSTM+CRF)": {k: ner_scores["per_type"].get(k, {}).get("f1", 0.0) for k in ENTITY_LABELS},
        },
        "Entity Recognition F1 Comparison by Category (Official Test Split)",
        "Exact-Span F1",
        FIG / "ner_comparison_bar.png",
    )
    grouped_bar(
        {
            "Majority Baseline": {k: prev_maj["per_class"][k]["f1"] for k in RELATION_LABELS},
            "Keyword Baseline": {k: prev_kw["per_class"][k]["f1"] for k in RELATION_LABELS},
            "Previous SafeBuild (TF-IDF+LR)": {k: prev_rel["per_class"][k]["f1"] for k in RELATION_LABELS},
            "SafeBuild New (BERT-RE+Focal)": {k: re_scores["per_class"][k]["f1"] for k in RELATION_LABELS},
        },
        "Relation Classification F1 Comparison by Category (Official Test Split)",
        "F1 Score",
        FIG / "re_comparison_bar.png",
    )
    grouped_bar(
        {
            "Previous SafeBuild (LR / TF-IDF)": {
                "NER Micro-F1": prev_ner["micro"]["f1"],
                "NER Macro-F1": prev_ner["macro"]["f1"],
                "RE Accuracy": prev_rel["accuracy"],
                "RE Macro-F1": prev_rel["macro"]["f1"],
                "RE Weighted-F1": prev_rel["weighted"]["f1"],
            },
            "SafeBuild New (PAL-TF BERT)": {
                "NER Micro-F1": ner_scores["micro"]["f1"],
                "NER Macro-F1": ner_scores["macro"]["f1"],
                "RE Accuracy": re_scores["accuracy"],
                "RE Macro-F1": re_scores["macro"]["f1"],
                "RE Weighted-F1": re_scores["weighted"]["f1"],
            },
        },
        "Overall Benchmark Comparison: Previous SafeBuild vs SafeBuild New (PAL-TF)",
        "Score",
        FIG / "overall_benchmark_bar.png",
        colors=["#6b7a89", "#0f7b6c"],
    )
    active_learning_curve(ner_al_history, re_al_history, FIG / "active_learning_curve.png")
    confidence_buckets_chart(ner_al_history, re_al_history, FIG / "confidence_distribution.png")
    confusion_heatmap(
        ner_type_cm["confusion"],
        type_labels,
        "SafeBuild New (BERT+BiLSTM+CRF) Entity Confusion Matrix",
        FIG / "ner_confusion_new.png",
    )
    confusion_heatmap(
        re_scores["confusion"],
        list(RELATION_LABELS),
        "SafeBuild New (BERT Entity-Marker + Focal Loss) Relation Confusion Matrix",
        FIG / "re_confusion_new.png",
    )
    rule_validation_chart(check_rates, FIG / "rule_validation_summary.png")
    ci_comparison_chart(
        [
            {
                "name": "NER Micro-F1 (Previous LR)",
                "point": prev_ner["micro"]["f1"],
                "low": previous["ner"]["bootstrap"]["micro_f1"]["ci95"][0],
                "high": previous["ner"]["bootstrap"]["micro_f1"]["ci95"][1],
            },
            {
                "name": "NER Micro-F1 (New BERT+CRF)",
                "point": ner_scores["micro"]["f1"],
                "low": ner_boot["micro_f1"]["ci95"][0],
                "high": ner_boot["micro_f1"]["ci95"][1],
            },
            {
                "name": "NER Macro-F1 (Previous LR)",
                "point": prev_ner["macro"]["f1"],
                "low": previous["ner"]["bootstrap"]["macro_f1"]["ci95"][0],
                "high": previous["ner"]["bootstrap"]["macro_f1"]["ci95"][1],
            },
            {
                "name": "NER Macro-F1 (New BERT+CRF)",
                "point": ner_scores["macro"]["f1"],
                "low": ner_boot["macro_f1"]["ci95"][0],
                "high": ner_boot["macro_f1"]["ci95"][1],
            },
            {
                "name": "RE Macro-F1 (Previous TF-IDF)",
                "point": prev_rel["macro"]["f1"],
                "low": previous["relation"]["bootstrap_macro_f1"]["ci95"][0],
                "high": previous["relation"]["bootstrap_macro_f1"]["ci95"][1],
            },
            {
                "name": "RE Macro-F1 (New BERT-RE)",
                "point": re_scores["macro"]["f1"],
                "low": re_boot_macro["ci95"][0],
                "high": re_boot_macro["ci95"][1],
            },
        ],
        FIG / "ci_comparison.png",
    )

    elapsed = round(time.time() - t0, 1)
    summary_new = {
        "system": "SafeBuild New (PAL-TF)",
        "paper_doi": PAPER_DOI,
        "backbone": DEFAULT_BERT_MODEL,
        "device": str(device),
        "runtime_seconds": elapsed,
        "thresholds": {"T_high": T_HIGH, "T_low": T_LOW},
        "ner": {
            "model": ner_scores,
            "bootstrap": ner_boot,
            "type_accuracy": ner_type_cm["accuracy"],
            "test_confidence_buckets": bucket_counts(ner_test_confs),
            "active_learning": ner_al_history,
        },
        "relation": {
            "model": re_scores,
            "bootstrap_macro_f1": re_boot_macro,
            "bootstrap_weighted_f1": re_boot_weighted,
            "test_confidence_buckets": bucket_counts(re_test_confs),
            "active_learning": re_al_history,
        },
        "rule_validation": {
            "total_rules_checked": total_checked_rules,
            "valid_rules": total_valid_rules,
            "rejected_rules": total_checked_rules - total_valid_rules,
            "pass_rate": (total_valid_rules / total_checked_rules) if total_checked_rules else 1.0,
            "check_pass_rates": check_rates,
            "sample_validated": sample_validated,
        },
        "comparison": {
            "previous": {
                "ner_micro_f1": prev_ner["micro"]["f1"],
                "ner_macro_f1": prev_ner["macro"]["f1"],
                "ner_token_acc": previous["ner"]["token_mcnemar_vs_gazetteer"]["model_accuracy"],
                "re_accuracy": prev_rel["accuracy"],
                "re_macro_f1": prev_rel["macro"]["f1"],
                "re_weighted_f1": prev_rel["weighted"]["f1"],
            },
            "new": {
                "ner_micro_f1": ner_scores["micro"]["f1"],
                "ner_macro_f1": ner_scores["macro"]["f1"],
                "ner_token_acc": ner_mcnemar_vs_prev["new_accuracy"],
                "re_accuracy": re_scores["accuracy"],
                "re_macro_f1": re_scores["macro"]["f1"],
                "re_weighted_f1": re_scores["weighted"]["f1"],
            },
            "ner_paired_vs_prev": ner_paired_vs_prev,
            "ner_mcnemar_vs_prev": ner_mcnemar_vs_prev,
            "re_paired_macro_vs_prev": re_paired_macro_vs_prev,
            "re_paired_weighted_vs_prev": re_paired_weighted_vs_prev,
            "re_mcnemar_vs_prev": re_mcnemar_vs_prev,
        },
        "hypotheses": hypotheses,
    }
    (ROOT / "results" / "summary_new.json").write_text(json.dumps(summary_new, indent=2), encoding="utf-8")

    from safebuild_new.report_doc import build_comparison_report

    report_path = build_comparison_report(
        previous,
        summary_new,
        FIG,
        ROOT / "report" / "SafeBuild_New_PAL-TF_Comparison_Report.docx",
    )
    print(f"DONE in {elapsed}s", flush=True)
    print(f"NER micro-F1: prev={prev_ner['micro']['f1']:.3f} -> new={ner_scores['micro']['f1']:.3f}", flush=True)
    print(f"NER macro-F1: prev={prev_ner['macro']['f1']:.3f} -> new={ner_scores['macro']['f1']:.3f}", flush=True)
    print(f"RE  accuracy: prev={prev_rel['accuracy']:.3f} -> new={re_scores['accuracy']:.3f}", flush=True)
    print(f"RE  macro-F1: prev={prev_rel['macro']['f1']:.3f} -> new={re_scores['macro']['f1']:.3f}", flush=True)
    print(f"RE  weighted: prev={prev_rel['weighted']['f1']:.3f} -> new={re_scores['weighted']['f1']:.3f}", flush=True)
    print(f"Report: {report_path}", flush=True)


if __name__ == "__main__":
    main()
