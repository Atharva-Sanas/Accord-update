"""Flask backend for SafeBuild New (PAL-TF live BERT+BiLSTM+CRF & BERT-RE inference)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import torch
from flask import Flask, jsonify, request, send_from_directory

torch.set_num_threads(1)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from safebuild_new.active_learning import confidence_category  # noqa: E402
from safebuild_new.bert_ner import (  # noqa: E402
    BiLSTMCRFHead,
    encode_sentences_bert,
    load_bert_ner_backbone,
    predict_ner_head,
)
from safebuild_new.bert_re import (  # noqa: E402
    BertRelationHead,
    encode_relation_pairs_bert,
    predict_re_head,
    tag_span_pair,
)
from safebuild_new.config import DEFAULT_BERT_MODEL, T_HIGH, T_LOW  # noqa: E402
from safebuild_new.preprocess import (  # noqa: E402
    keyword_filter,
    self_contained_decision,
    split_sentences,
    word_tokens,
)
from safebuild_new.rule_validator import validate_rules  # noqa: E402
from safebuild_new.spans import spans_from_labels  # noqa: E402

STATIC_DIR = ROOT / "web" / "static"
FIG_DIR = ROOT / "results" / "figures"
CKPT_DIR = ROOT / "checkpoints"

app = Flask(__name__, static_folder=str(STATIC_DIR), static_url_path="")
_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_MODELS: dict = {}


def _load_models() -> None:
    if _MODELS:
        return
    ner_ckpt = torch.load(CKPT_DIR / "bert_ner.pt", map_location=_DEVICE, weights_only=False)
    re_ckpt = torch.load(CKPT_DIR / "bert_re.pt", map_location=_DEVICE, weights_only=False)
    model_name = ner_ckpt.get("model_name", DEFAULT_BERT_MODEL)

    bert, tokenizer = load_bert_ner_backbone(model_name, _DEVICE)
    ner_head = BiLSTMCRFHead(input_dim=ner_ckpt["input_dim"]).to(_DEVICE)
    ner_head.load_state_dict(ner_ckpt["state_dict"])
    ner_head.eval()

    re_head = BertRelationHead(
        input_dim=re_ckpt["input_dim"],
        hidden_dim=re_ckpt["hidden_dim"],
    ).to(_DEVICE)
    re_head.load_state_dict(re_ckpt["state_dict"])
    re_head.eval()

    _MODELS["bert"] = bert
    _MODELS["tokenizer"] = tokenizer
    _MODELS["ner_head"] = ner_head
    _MODELS["re_head"] = re_head


@app.route("/")
def index():
    return send_from_directory(str(STATIC_DIR), "index.html")


@app.route("/figures/<path:filename>")
def figures(filename: str):
    return send_from_directory(str(FIG_DIR), filename)


@app.route("/api/summary")
def api_summary():
    path = ROOT / "results" / "summary_new.json"
    if not path.exists():
        return jsonify({"error": "Run run_paltf.py first to generate results."}), 404
    return jsonify(json.loads(path.read_text(encoding="utf-8")))


@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    _load_models()
    payload = request.get_json(force=True) or {}
    text = (payload.get("text") or "").strip()
    if not text:
        return jsonify({"error": "Provide at least one regulatory sentence."}), 400
    t_high = float(payload.get("t_high", T_HIGH))
    t_low = float(payload.get("t_low", T_LOW))
    jurisdiction = payload.get("jurisdiction", "England")
    document = payload.get("document", "Building Regulations")
    show_none = bool(payload.get("show_none", False))

    sentences = split_sentences(text)
    results = []
    for sent in sentences:
        tokens = word_tokens(sent)
        filt = keyword_filter(sent)
        contained = self_contained_decision(sent)
        embs = encode_sentences_bert(_MODELS["bert"], _MODELS["tokenizer"], [tokens], _DEVICE)
        pred_labs_list, ner_confs, ner_ents = predict_ner_head(_MODELS["ner_head"], embs, _DEVICE)
        labels = pred_labs_list[0]
        ner_conf = ner_confs[0]
        ner_ent = ner_ents[0]
        spans = spans_from_labels(labels)
        entities = [
            {"id": f"e{idx + 1}", "text": " ".join(tokens[s:e]), "type": t, "start": s, "end": e}
            for idx, (s, e, t) in enumerate(spans)
        ]

        pair_texts, pair_meta = [], []
        for i in range(len(spans)):
            for j in range(i + 1, len(spans)):
                pair_texts.append(
                    tag_span_pair(tokens, (spans[i][0], spans[i][1]), (spans[j][0], spans[j][1]))
                )
                a, b = (spans[i], spans[j]) if spans[i][0] <= spans[j][0] else (spans[j], spans[i])
                pair_meta.append((a, b, f"e{i + 1}", f"e{j + 1}"))

        relations = []
        if pair_texts:
            feats = encode_relation_pairs_bert(_MODELS["bert"], _MODELS["tokenizer"], pair_texts, _DEVICE)
            r_preds, r_confs, r_ents = predict_re_head(_MODELS["re_head"], feats, _DEVICE)
            for (a, b, sid, tid), r_lab, r_conf, r_ent in zip(pair_meta, r_preds, r_confs, r_ents):
                relations.append(
                    {
                        "relation_type": r_lab,
                        "score": round(r_conf, 4),
                        "entropy": round(r_ent, 4),
                        "confidence_tier": confidence_category(r_conf, t_high=t_high, t_low=t_low),
                        "source": sid,
                        "target": tid,
                        "head_text": " ".join(tokens[a[0] : a[1]]),
                        "tail_text": " ".join(tokens[b[0] : b[1]]),
                        "head_type": a[2],
                        "tail_type": b[2],
                    }
                )

        validation = validate_rules(
            sent,
            entities,
            relations,
            source_ref={"jurisdiction": jurisdiction, "document": document},
        )
        visible_relations = [r for r in relations if show_none or r["relation_type"] != "none"]
        results.append(
            {
                "sentence": sent,
                "tokens": tokens,
                "labels": labels,
                "entities": entities,
                "filter": filt,
                "self_contained": contained,
                "ner_confidence": round(ner_conf, 4),
                "ner_entropy": round(ner_ent, 4),
                "ner_tier": confidence_category(ner_conf, t_high=t_high, t_low=t_low),
                "relations": visible_relations,
                "validation": validation,
            }
        )

    return jsonify({"results": results})


if __name__ == "__main__":
    _load_models()
    print("SafeBuild New server running on http://0.0.0.0:8787/", flush=True)
    app.run(host="0.0.0.0", port=8787, debug=False)
