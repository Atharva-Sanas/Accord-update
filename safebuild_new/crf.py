"""Exact Linear-Chain Conditional Random Field (CRF) layer in PyTorch.

Implements:
- Forward algorithm for the log-partition function log Z(x)
- Exact negative log-likelihood loss: -(score(x, y) - log Z(x))
- Viterbi decoding for the globally optimal tag sequence y*
- Sequence confidence via normalized log-probability exp((score(x, y*) - log Z(x)) / L)
"""

from __future__ import annotations

import torch
import torch.nn as nn


class LinearChainCRF(nn.Module):
    def __init__(self, num_tags: int):
        super().__init__()
        self.num_tags = num_tags
        self.start_transitions = nn.Parameter(torch.empty(num_tags))
        self.end_transitions = nn.Parameter(torch.empty(num_tags))
        self.transitions = nn.Parameter(torch.empty(num_tags, num_tags))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.uniform_(self.start_transitions, -0.1, 0.1)
        nn.init.uniform_(self.end_transitions, -0.1, 0.1)
        nn.init.uniform_(self.transitions, -0.1, 0.1)

    def _compute_log_partition(self, emissions: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # emissions: (B, T, C), mask: (B, T) bool
        batch_size, seq_len, _ = emissions.shape
        score = self.start_transitions + emissions[:, 0]  # (B, C)
        for t in range(1, seq_len):
            broadcast_score = score.unsqueeze(2)  # (B, C, 1)
            broadcast_emit = emissions[:, t].unsqueeze(1)  # (B, 1, C)
            next_score = broadcast_score + self.transitions + broadcast_emit  # (B, C, C)
            next_score = torch.logsumexp(next_score, dim=1)  # (B, C)
            m = mask[:, t].unsqueeze(1)
            score = torch.where(m, next_score, score)
        score = score + self.end_transitions
        return torch.logsumexp(score, dim=1)  # (B,)

    def _compute_gold_score(
        self, emissions: torch.Tensor, tags: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        batch_size, seq_len, _ = emissions.shape
        batch_idx = torch.arange(batch_size, device=emissions.device)
        score = self.start_transitions[tags[:, 0]] + emissions[batch_idx, 0, tags[:, 0]]
        for t in range(1, seq_len):
            step = self.transitions[tags[:, t - 1], tags[:, t]] + emissions[batch_idx, t, tags[:, t]]
            score = score + step * mask[:, t].float()
        last_idx = mask.long().sum(dim=1) - 1
        last_tags = tags[batch_idx, last_idx]
        score = score + self.end_transitions[last_tags]
        return score

    def forward(
        self, emissions: torch.Tensor, tags: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        """Mean negative log-likelihood over the batch."""
        log_z = self._compute_log_partition(emissions, mask)
        gold = self._compute_gold_score(emissions, tags, mask)
        nll = log_z - gold
        return nll.mean()

    @torch.no_grad()
    def decode(
        self, emissions: torch.Tensor, mask: torch.Tensor
    ) -> tuple[list[list[int]], list[float]]:
        """Viterbi decoding returning best paths and length-normalized sequence confidences."""
        batch_size, seq_len, _ = emissions.shape
        score = self.start_transitions + emissions[:, 0]  # (B, C)
        history: list[torch.Tensor] = []

        for t in range(1, seq_len):
            broadcast_score = score.unsqueeze(2)  # (B, C, 1)
            next_score = broadcast_score + self.transitions  # (B, C, C)
            best_score, best_prev = next_score.max(dim=1)  # (B, C)
            best_score = best_score + emissions[:, t]
            m = mask[:, t].unsqueeze(1)
            score = torch.where(m, best_score, score)
            history.append(best_prev)

        score = score + self.end_transitions
        best_seq_scores, best_last_tags = score.max(dim=1)  # (B,)
        log_z = self._compute_log_partition(emissions, mask)
        lengths = mask.long().sum(dim=1)

        paths: list[list[int]] = []
        confidences: list[float] = []
        for b in range(batch_size):
            seq_l = int(lengths[b].item())
            last_tag = int(best_last_tags[b].item())
            path = [last_tag]
            for t in range(seq_l - 2, -1, -1):
                last_tag = int(history[t][b, last_tag].item())
                path.append(last_tag)
            path.reverse()
            paths.append(path)
            # Length-normalized sequence probability in (0, 1]
            norm_log_prob = float((best_seq_scores[b] - log_z[b]).item()) / max(seq_l, 1)
            confidences.append(float(torch.exp(torch.tensor(norm_log_prob)).clamp(0.0, 1.0).item()))

        return paths, confidences
