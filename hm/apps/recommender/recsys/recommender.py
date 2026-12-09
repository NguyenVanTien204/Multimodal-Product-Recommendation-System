"""H&M serving pipeline: tower + time-aware serving rule -> 7 candidate sources -> 24 features -> LightGBM.

Ported from notebooks/02_hm_retrieval.ipynb (tower, serving rule) and
03_hm_reranking_evaluation.ipynb (item stats, candidates, `featurize`). The notebook is the
reference: scripts/parity_check.py runs both on the same users and compares candidates and the
24-column feature matrix, so keep the arithmetic here identical to it.

Everything is item-level and computed once at construction for a fixed "shop clock" (`as_of`):
only transactions strictly before `as_of` are used, exactly like the test cutoff in the thesis.
"""

# Layout: config.py (constants, types), loading.py (bundle), stats.py (item statistics), candidates.py (sources),
# features.py (24 features); this file holds the class, ranking and the public API.
from __future__ import annotations

from typing import Sequence

import numpy as np
import torch

from .candidates import CandidateGeneration
from .config import SOURCES, HMConfig, Recommendation, RecommendResult
from .features import Featurization
from .loading import ArtifactLoading
from .stats import ItemStatistics


def interleave_cold(ranked: Sequence[int], cold_list: Sequence[int], every: int) -> list[int]:
    """Keep the reranker order but give positions every, 2*every, ... to the cold channel (in channel order)."""
    cold_set = set(cold_list)
    main = [x for x in ranked if x not in cold_set]
    out: list[int] = []
    mi = ci = 0
    while mi < len(main) or ci < len(cold_list):
        if ((len(out) + 1) % every == 0 and ci < len(cold_list)) or mi >= len(main):
            out.append(cold_list[ci])
            ci += 1
        else:
            out.append(main[mi])
            mi += 1
    return out


class HMRecommender(ArtifactLoading, ItemStatistics, CandidateGeneration, Featurization):
    def __init__(
        self,
        *,
        item_ids: list[str],
        table: torch.Tensor,
        degree: np.ndarray,
        serving: dict,
        content: np.ndarray,
        attr_codes: dict[str, np.ndarray],
        counts: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        booster,
        as_of_day: int,
        device: torch.device,
        config: HMConfig = HMConfig(),
    ) -> None:
        self.cfg = config
        self.device = device
        self.item_ids = item_ids
        self.n_items = len(item_ids)
        self.item2idx = {item_id: i + 1 for i, item_id in enumerate(item_ids)}
        self.table = table.to(device)
        self.degree = degree
        self.cold_t = torch.tensor(degree == 0, device=device)
        self.serving = {"active_days": 0, "cold_bonus": 0.0, "pop_weight": 0.0, **(serving or {})}
        self.content_t = torch.from_numpy(content).to(device)
        self.attr = attr_codes
        self.booster = booster
        self.as_of_day = as_of_day
        self.stats = self._item_stats(*counts, cutoff=as_of_day)

    # ------------------------------------------------------------------ public
    @torch.no_grad()
    def candidates_and_features(self, histories: list[list[int]]) -> list[dict]:
        """For each history (catalog indices, oldest first): union of candidates, feature matrix, raw tower scores, cold list."""
        b = self._batch_state(histories)
        out = []
        for i, hist in enumerate(histories):
            sources = self._build_sources(b, i, hist)
            union = list(dict.fromkeys(item for name in SOURCES for item in sources[name] if item != 0))
            x, raw = self._featurize(b, i, union, hist, sources)
            out.append({"items": np.asarray(union), "x": x, "raw": raw, "cold_list": sources["cold"], "sources": sources})
        return out

    def rank_many(
        self,
        histories: list[list[int]],
        *,
        cold_every: int = 0,
        exclude: Sequence[Sequence[int]] | None = None,
        allowed: np.ndarray | None = None,
        batch_size: int = 32,
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """Ranked (item indices, reranker scores) per history.

        `exclude[i]`: indices to drop for user i (e.g. already in cart); `allowed`: bool array over 0..n_items,
        items with False are never returned (e.g. no image in the shop). With `cold_every > 0` the cold channel
        owns positions every, 2*every, ... (scored 0.0: they come from the CLIP channel, not from the ranker).
        """
        results: list[tuple[np.ndarray, np.ndarray]] = []
        for start in range(0, len(histories), batch_size):
            chunk = histories[start:start + batch_size]
            for j, g in enumerate(self.candidates_and_features(chunk)):
                scores = self.booster.predict(g["x"])
                order = np.argsort(-scores, kind="stable")
                ranked, ranked_scores = g["items"][order].tolist(), dict(zip(g["items"][order].tolist(), scores[order].tolist()))
                cold_list = g["cold_list"]
                banned = set(exclude[start + j]) if exclude is not None else set()
                if allowed is not None:
                    banned |= set(np.flatnonzero(~allowed).tolist())
                if cold_every:
                    cold_list = [c for c in cold_list if c not in banned]
                    ranked = interleave_cold(ranked, cold_list, cold_every)
                ranked = [r for r in ranked if r not in banned]
                results.append((np.asarray(ranked, dtype="int64"), np.asarray([ranked_scores.get(r, 0.0) for r in ranked])))
        return results

    def recommend(
        self,
        history_item_ids: list[str],
        k: int = 10,
        *,
        cold_every: int = 0,
        exclude_history: bool = True,
        allowed: np.ndarray | None = None,
        exclude_item_ids: Sequence[str] = (),
    ) -> RecommendResult:
        """`history_item_ids`: article_id strings (e.g. '0108775015'), most recent last. Unknown ids are ignored.
        `exclude_item_ids`: never returned, whatever `exclude_history` says (items the shopper rejected)."""
        hist = [self.item2idx[i] for i in history_item_ids if i in self.item2idx]
        banned = [self.item2idx[i] for i in exclude_item_ids if i in self.item2idx]
        exclude = [*(hist if exclude_history else []), *banned]
        ranked, scores = self.rank_many([hist], cold_every=cold_every, exclude=[exclude] if exclude else None, allowed=allowed)[0]
        recs = [Recommendation(item_id=self.item_ids[int(i) - 1], score=float(s)) for i, s in zip(ranked[:k], scores[:k])]
        return RecommendResult(recommendations=recs, source="hm_reranker" if hist else "hm_reranker_no_history")
