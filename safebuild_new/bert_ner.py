"""Improvement 1: Pretrained BERT Contextual Embeddings + BiLSTM + Linear-Chain CRF (NER).

Architecture:
    Regulatory sentence
    -> BERT WordPiece tokenizer + pretrained BERT contextual encoder (google/bert_uncased_L-4_H-512_A-8)
    -> Mean-pooled subword-to-word contextual BERT embeddings (H = 512)
    -> 2-layer Bidirectional LSTM sequence encoder
    -> LayerNorm + Dropout + Linear emission projection + Linear-Chain CRF
    -> Viterbi-decoded IOB entity labels + length-normalized CRF confidence + token entropy
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, BertModel

from safebuild_new.config import (
    DEFAULT_BERT_MODEL,
    DEFAULT_TOKENIZER_NAME,
    DROPOUT,
    ID_TO_IOB,
    IOB_LABELS,
    IOB_TO_ID,
    LSTM_HIDDEN,
    MAX_SEQ_LEN_NER,
    WEIGHT_DECAY,
)
from safebuild_new.crf import LinearChainCRF
from safebuild_new.spans import repair_iob


class BiLSTMCRFHead(nn.Module):
    def __init__(
        self,
        input_dim: int = 512,
        num_tags: int = len(IOB_LABELS),
        lstm_hidden: int = LSTM_HIDDEN,
        dropout: float = DROPOUT,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.num_tags = num_tags
        self.in_norm = nn.LayerNorm(input_dim)
        self.dropout = nn.Dropout(dropout)
        self.bilstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=lstm_hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.out_norm = nn.LayerNorm(lstm_hidden * 2)
        self.classifier = nn.Linear(lstm_hidden * 2, num_tags)
        self.crf = LinearChainCRF(num_tags)

    def emissions(self, word_embs: torch.Tensor) -> torch.Tensor:
        x = self.dropout(self.in_norm(word_embs))
        lstm_out, _ = self.bilstm(x)
        return self.classifier(self.dropout(self.out_norm(lstm_out)))

    def forward(
        self,
        word_embs: torch.Tensor,
        word_mask: torch.Tensor,
        tags: torch.Tensor | None = None,
    ):
        emit = self.emissions(word_embs)
        if tags is not None:
            return self.crf(emit, tags, word_mask)
        paths, confidences = self.crf.decode(emit, word_mask)
        probs = torch.softmax(emit, dim=-1)
        ent = -(probs * torch.log(probs.clamp(min=1e-9))).sum(dim=-1)
        max_ent = math.log(self.num_tags)
        mean_ent = []
        for b in range(emit.size(0)):
            m = word_mask[b]
            mean_ent.append(float(ent[b][m].mean().item()) / max_ent if m.any() else 0.0)
        return paths, confidences, mean_ent


@torch.no_grad()
def encode_sentences_bert(
    bert: BertModel,
    tokenizer,
    token_rows: list[list[str]],
    device: torch.device,
    batch_size: int = 32,
    max_len: int = MAX_SEQ_LEN_NER,
) -> list[torch.Tensor]:
    """Extract contextual BERT word embeddings (mean-pooled over subwords) for each sentence."""
    bert.eval()
    hidden = bert.config.hidden_size
    results: list[torch.Tensor] = []

    for start in range(0, len(token_rows), batch_size):
        chunk = token_rows[start : start + batch_size]
        enc = tokenizer(
            chunk,
            is_split_into_words=True,
            truncation=True,
            max_length=max_len,
            padding=True,
            return_tensors="pt",
        )
        out = bert(
            input_ids=enc["input_ids"].to(device),
            attention_mask=enc["attention_mask"].to(device),
        ).last_hidden_state.cpu()

        for b, tokens in enumerate(chunk):
            word_ids = enc.word_ids(batch_index=b)
            n_words = len(tokens)
            word_mat = torch.zeros((n_words, hidden), dtype=torch.float32)
            counts = torch.zeros(n_words, dtype=torch.float32)
            for sub_i, w_id in enumerate(word_ids):
                if w_id is None or w_id >= n_words:
                    continue
                word_mat[w_id] += out[b, sub_i]
                counts[w_id] += 1.0
            valid = counts > 0
            word_mat[valid] /= counts[valid].unsqueeze(-1)
            results.append(word_mat)

    return results


class _CachedNERDataset(Dataset):
    def __init__(self, embs: list[torch.Tensor], label_rows: list[list[str]] | None):
        self.embs = embs
        self.labels = label_rows

    def __len__(self) -> int:
        return len(self.embs)

    def __getitem__(self, idx: int) -> dict:
        item = {"emb": self.embs[idx]}
        if self.labels is not None:
            item["tags"] = [IOB_TO_ID.get(lab, 0) for lab in self.labels[idx]]
        return item


def _collate_cached_ner(batch: list[dict]) -> dict:
    max_w = max(x["emb"].size(0) for x in batch)
    dim = batch[0]["emb"].size(1)
    embs = torch.zeros((len(batch), max_w, dim), dtype=torch.float32)
    mask = torch.zeros((len(batch), max_w), dtype=torch.bool)
    has_tags = "tags" in batch[0]
    tags = torch.zeros((len(batch), max_w), dtype=torch.long) if has_tags else None
    lens = []
    for i, x in enumerate(batch):
        l = x["emb"].size(0)
        embs[i, :l] = x["emb"]
        mask[i, :l] = True
        lens.append(l)
        if has_tags:
            tags[i, :l] = torch.tensor(x["tags"][:l], dtype=torch.long)
    out = {"embs": embs, "mask": mask, "lens": lens}
    if has_tags:
        out["tags"] = tags
    return out


def train_ner_head(
    head: BiLSTMCRFHead,
    embs: list[torch.Tensor],
    label_rows: list[list[str]],
    epochs: int,
    device: torch.device,
    lr: float = 2e-3,
    batch_size: int = 32,
    optimizer=None,
) -> list[float]:
    loader = DataLoader(
        _CachedNERDataset(embs, label_rows),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=_collate_cached_ner,
    )
    if optimizer is None:
        optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    head.train()
    losses = []
    for _ in range(epochs):
        total, steps = 0.0, 0
        for batch in loader:
            optimizer.zero_grad()
            loss = head(
                batch["embs"].to(device),
                batch["mask"].to(device),
                batch["tags"].to(device),
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            optimizer.step()
            total += float(loss.item())
            steps += 1
        losses.append(total / max(steps, 1))
    return losses


@torch.no_grad()
def predict_ner_head(
    head: BiLSTMCRFHead,
    embs: list[torch.Tensor],
    device: torch.device,
    batch_size: int = 64,
) -> tuple[list[list[str]], list[float], list[float]]:
    head.eval()
    loader = DataLoader(
        _CachedNERDataset(embs, None),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=_collate_cached_ner,
    )
    all_labels, all_confs, all_ents = [], [], []
    for batch in loader:
        paths, confs, ents = head(batch["embs"].to(device), batch["mask"].to(device))
        for path, length, conf, ent in zip(paths, batch["lens"], confs, ents):
            labels = repair_iob([ID_TO_IOB[i] for i in path[:length]])
            all_labels.append(labels)
            all_confs.append(float(conf))
            all_ents.append(float(ent))
    return all_labels, all_confs, all_ents


def load_bert_ner_backbone(model_name: str = DEFAULT_BERT_MODEL, device: torch.device | None = None):
    device = device or torch.device("cpu")
    torch.set_num_threads(1)
    try:
        tokenizer = AutoTokenizer.from_pretrained(DEFAULT_TOKENIZER_NAME, local_files_only=True)
        bert = BertModel.from_pretrained(
            model_name, local_files_only=True, attn_implementation="eager"
        ).to(device)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(DEFAULT_TOKENIZER_NAME)
        bert = BertModel.from_pretrained(model_name, attn_implementation="eager").to(device)
    bert.eval()
    return bert, tokenizer
