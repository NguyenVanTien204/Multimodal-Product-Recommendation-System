"""Per-batch user state (tower + serving rule) and the 7 candidate sources."""
from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F


def _unique_recent(history: Sequence[int], limit: int) -> list[int]:
    return list(dict.fromkeys(reversed(history)))[:limit]


class CandidateGeneration:
    # -------------------------------------------------------- per-batch state
    @torch.no_grad()
    def _batch_state(self, histories: list[list[int]]) -> dict:
        cfg, st = self.cfg, self.stats
        hs = [h[-cfg.maxlen:] for h in histories]
        X = torch.tensor([[0] * (cfg.maxlen - len(h)) + h for h in hs], device=self.device)

        mask = X.ne(0)
        weights = torch.arange(1, X.shape[1] + 1, device=self.device)[None] * mask
        query = (self.table[X] * weights[:, :, None]).sum(1) / weights.sum(1, keepdim=True).clamp_min(1)
        query = F.normalize(query, dim=1)
        scores = query @ self.table.T
        scores[:, 0] = -torch.inf

        content = self.content_t
        anchor3 = F.normalize(content[X[:, -3:]].sum(1), dim=1)
        anchor_all = F.normalize(content[X].sum(1), dim=1)
        anchor10 = F.normalize(content[X[:, -10:]].sum(1), dim=1)

        cold_top = np.zeros((len(histories), 0), dtype="int64")
        if cfg.cold_k and len(st["cold_pool_t"]):
            usim = anchor10 @ st["cold_pool_vecs"].T
            usim_z = (usim - usim.mean(1, keepdim=True)) / usim.std(1, keepdim=True).clamp_min(1e-6)
            pick = (0.5 * usim_z + st["cold_prior_z_t"][None]).topk(min(cfg.cold_k, usim.shape[1]), dim=1).indices
            cold_top = st["cold_pool_t"][pick].cpu().numpy()

        content_scores = anchor3 @ content.T
        content_scores[:, 0] = -torch.inf

        serve = scores.clone()
        if self.serving["pop_weight"]:
            serve += self.serving["pop_weight"] * st["log_recent_t"][None]
        if self.serving["cold_bonus"]:
            serve[:, self.cold_t] += self.serving["cold_bonus"]
        if st["inactive_t"] is not None:
            serve[:, st["inactive_t"]] = -torch.inf
        serve[:, 0] = -torch.inf
        return {
            "scores": scores, "sorted": scores.sort(dim=1).values, "mu": scores[:, 1:].mean(1),
            "sd": scores[:, 1:].std(1).clamp_min(1e-6),
            "tower_top": serve.topk(cfg.tower_k, dim=1).indices.cpu().numpy(),
            "content_top": content_scores.topk(cfg.content_k, dim=1).indices.cpu().numpy(),
            "anchor3": anchor3, "anchor_all": anchor_all, "cold_top": cold_top,
        }

    def _build_sources(self, b: dict, i: int, hist_full: list[int]) -> dict[str, list[int]]:
        st, cfg = self.stats, self.cfg
        new_pool = st["new_pool"]
        new_top: list[int] = []
        if len(new_pool):
            sim = self.content_t[torch.from_numpy(new_pool).to(self.device)] @ b["anchor3"][i]
            new_top = new_pool[sim.topk(min(cfg.new_k, len(new_pool))).indices.cpu().numpy()].tolist()
        return {
            "tower": b["tower_top"][i].tolist(), "recent": st["recent_ranked"], "repeat": _unique_recent(hist_full, cfg.repeat_k),
            "new": new_top, "content": b["content_top"][i].tolist(), "popular": st["popular_ranked"], "cold": b["cold_top"][i].tolist(),
        }
