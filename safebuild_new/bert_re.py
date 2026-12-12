"""Improvement 2: BERT-based Relation Classification with Entity-Span Pooling & Focal Loss.

Architecture:
    Sentence with entity markers <e1>...</e1> and <e2>...</e2>
    -> Pretrained BERT contextual encoder (google/bert_uncased_L-4_H-512_A-8)
    -> Entity-aware contextual pooling: [h_[CLS] ; h_E1 ; h_E2 ; h_MID] in R^{4H}
    -> Residual MLP (LayerNorm -> Linear(4H, H) -> GELU -> Dropout -> Linear(H, 10)) + Softmax
    -> Trained with Class-Weighted Focal Loss (gamma = 2.0) to handle frequent vs rare class imbalance
"""

from __future__ import annotations

import math
import re
from collections import Counter

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer, BertModel

from safebuild_new.config import (
    DEFAULT_BERT_MODEL,
    DEFAULT_TOKENIZER_NAME,
    DROPOUT,
    FOCAL_GAMMA,
    ID_TO_REL,
    MAX_SEQ_LEN_RE,
    REL_TO_ID,
    RELATION_LABELS,
    WEIGHT_DECAY,
)

_E1_RE = re.compile(r"<e1>(.*?)</e1>", re.IGNORECASE | re.DOTALL)
_E2_RE = re.compile(r"<e2>(.*?)</e2>", re.IGNORECASE | re.DOTALL)
_TAG_RE = re.compile(r"</?e[12]>", re.IGNORECASE)


def tag_span_pair(tokens: list[str], span_a: tuple[int, int], span_b: tuple[int, int]) -> str:
    first, second = (span_a, span_b) if span_a[0] <= span_b[0] else (span_b, span_a)
    out = []
    for i, tok in enumerate(tokens):
        if i == first[0]:
            out.append("<e1>")
        if i == second[0]:
            out.append("<e2>")
        out.append(tok)
        if i == first[1] - 1:
            out.append("</e1>")
        if i == second[1] - 1:
            out.append("</e2>")
    return " ".join(out)


def _char_spans_from_tagged(tagged: str) -> tuple[str, tuple[int, int], tuple[int, int]]:
    """Strip <e1>/<e2> tags while recording exact character spans of Entity 1 and Entity 2."""
    m1 = _E1_RE.search(tagged)
    m2 = _E2_RE.search(tagged)
    e1_txt = m1.group(1).strip() if m1 else ""
    e2_txt = m2.group(1).strip() if m2 else ""
    plain = re.sub(r"\s+", " ", _TAG_RE.sub("", tagged)).strip()
    p1 = plain.find(e1_txt) if e1_txt else 0
    if p1 < 0:
        p1 = 0
    e1_span = (p1, p1 + len(e1_txt))
    p2 = plain.find(e2_txt, e1_span[1]) if e2_txt else e1_span[1]
    if p2 < 0:
        p2 = plain.find(e2_txt) if e2_txt else e1_span[1]
    if p2 < 0:
        p2 = e1_span[1]
    e2_span = (p2, p2 + len(e2_txt))
    return plain, e1_span, e2_span


@torch.no_grad()
def encode_relation_pairs_bert(
    bert: BertModel,
    tokenizer,
    tagged_sentences: list[str],
    device: torch.device,
    batch_size: int = 32,
    max_len: int = MAX_SEQ_LEN_RE,
) -> torch.Tensor:
    """Extract [h_CLS ; h_E1 ; h_E2 ; h_MID] contextual BERT vectors (N, 4*H).

    Deduplicates identical underlying sentences so BERT runs once per unique
    sentence rather than once per entity pair (~5x speedup on CODE-ACCORD).
    """
    bert.eval()
    h = bert.config.hidden_size
    features = torch.zeros((len(tagged_sentences), h * 4), dtype=torch.float32)

    parsed = [_char_spans_from_tagged(s) for s in tagged_sentences]
    unique_texts: list[str] = []
    text_to_uid: dict[str, int] = {}
    uid_to_pairs: dict[int, list[tuple[int, tuple[int, int], tuple[int, int]]]] = {}
    for pair_idx, (plain, sp1, sp2) in enumerate(parsed):
        uid = text_to_uid.get(plain)
        if uid is None:
            uid = len(unique_texts)
            text_to_uid[plain] = uid
            unique_texts.append(plain)
            uid_to_pairs[uid] = []
        uid_to_pairs[uid].append((pair_idx, sp1, sp2))

    for start in range(0, len(unique_texts), batch_size):
        chunk = unique_texts[start : start + batch_size]
        enc = tokenizer(
            chunk,
            truncation=True,
            max_length=max_len,
            padding=True,
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        offsets = enc.pop("offset_mapping")
        seq_out = bert(
            input_ids=enc["input_ids"].to(device),
            attention_mask=enc["attention_mask"].to(device),
        ).last_hidden_state.cpu()

        for b in range(len(chunk)):
            uid = start + b
            off = offsets[b].tolist()
            cls_vec = seq_out[b, 0]
            for pair_idx, (s1, e1), (s2, e2) in uid_to_pairs[uid]:
                idx1, idx2, idx_mid = [], [], []
                mid_lo, mid_hi = min(e1, e2), max(s1, s2)
                for t, (cs, ce) in enumerate(off):
                    if cs == 0 and ce == 0:
                        continue
                    if ce > s1 and cs < e1:
                        idx1.append(t)
                    if ce > s2 and cs < e2:
                        idx2.append(t)
                    if cs >= mid_lo and ce <= mid_hi:
                        idx_mid.append(t)
                v1 = seq_out[b, idx1].mean(dim=0) if idx1 else cls_vec
                v2 = seq_out[b, idx2].mean(dim=0) if idx2 else cls_vec
                vm = seq_out[b, idx_mid].mean(dim=0) if idx_mid else (v1 + v2) * 0.5
                features[pair_idx] = torch.cat([cls_vec, v1, v2, vm], dim=-1)

    return features


class ClassWeightedFocalLoss(nn.Module):
    """Multi-class Focal Loss with smoothed inverse-frequency class weights:

        FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    """

    def __init__(self, class_weights: torch.Tensor, gamma: float = FOCAL_GAMMA):
        super().__init__()
        self.register_buffer("class_weights", class_weights)
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=-1)
        probs = torch.exp(log_probs)
        pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        log_pt = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        alpha_t = self.class_weights[targets]
        return (-alpha_t * ((1.0 - pt) ** self.gamma) * log_pt).mean()


def compute_class_weights(labels: list[str]) -> torch.Tensor:
    counts = Counter(labels)
    total = len(labels)
    num_classes = len(RELATION_LABELS)
    weights = []
    for lab in RELATION_LABELS:
        c = max(counts.get(lab, 1), 1)
        weights.append(min(math.sqrt(total / (num_classes * c)), 5.0))
    t = torch.tensor(weights, dtype=torch.float32)
    return t / t.mean()


class BertRelationHead(nn.Module):
    def __init__(
        self,
        input_dim: int = 512 * 4,
        hidden_dim: int = 512,
        num_classes: int = len(RELATION_LABELS),
        dropout: float = DROPOUT,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Dropout(dropout),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_re_head(
    head: BertRelationHead,
    feats: torch.Tensor,
    labels: list[str],
    epochs: int,
    device: torch.device,
    lr: float = 1.5e-3,
    batch_size: int = 64,
    optimizer=None,
) -> list[float]:
    y = torch.tensor([REL_TO_ID[lab] for lab in labels], dtype=torch.long)
    loader = DataLoader(TensorDataset(feats, y), batch_size=batch_size, shuffle=True)
    weights = compute_class_weights(labels).to(device)
    criterion = ClassWeightedFocalLoss(weights, gamma=FOCAL_GAMMA).to(device)
    if optimizer is None:
        optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    head.train()
    losses = []
    for _ in range(epochs):
        total, steps = 0.0, 0
        for bx, by in loader:
            optimizer.zero_grad()
            loss = criterion(head(bx.to(device)), by.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            optimizer.step()
            total += float(loss.item())
            steps += 1
        losses.append(total / max(steps, 1))
    return losses


@torch.no_grad()
def predict_re_head(
    head: BertRelationHead,
    feats: torch.Tensor,
    device: torch.device,
    batch_size: int = 128,
) -> tuple[list[str], list[float], list[float]]:
    head.eval()
    preds, confs, ents = [], [], []
    max_ent = math.log(len(RELATION_LABELS))
    for start in range(0, feats.size(0), batch_size):
        logits = head(feats[start : start + batch_size].to(device))
        probs = F.softmax(logits, dim=-1)
        top_p, top_idx = probs.max(dim=-1)
        ent = -(probs * torch.log(probs.clamp(min=1e-9))).sum(dim=-1) / max_ent
        for idx, p, e in zip(top_idx.tolist(), top_p.tolist(), ent.tolist()):
            preds.append(ID_TO_REL[idx])
            confs.append(float(p))
            ents.append(float(e))
    return preds, confs, ents


def load_bert_re_backbone(model_name: str = DEFAULT_BERT_MODEL, device: torch.device | None = None):
    device = device or torch.device("cpu")
    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_TOKENIZER_NAME)
    bert = BertModel.from_pretrained(model_name).to(device)
    bert.eval()
    return bert, tokenizer
