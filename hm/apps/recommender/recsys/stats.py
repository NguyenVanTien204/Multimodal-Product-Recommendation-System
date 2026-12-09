"""Item-level statistics at the shop clock, computed once at construction."""
from __future__ import annotations

import numpy as np
import torch


class ItemStatistics:
    # ------------------------------------------------------------------ stats
    def _launch_prior(self, first_seen: np.ndarray, cutoff: int) -> np.ndarray:
        """Mean top-k cosine of each item to items that first sold in the `prior_days` before cutoff."""
        new_ids = np.where((first_seen < cutoff) & (first_seen >= cutoff - self.cfg.prior_days))[0]
        prior = np.zeros(self.n_items + 1, dtype="float32")
        if len(new_ids) == 0:
            return prior
        new_vecs = self.content_t[torch.from_numpy(new_ids).to(self.device)]
        for start in range(1, self.n_items + 1, 8192):
            block = self.content_t[start:start + 8192] @ new_vecs.T
            prior[start:start + block.shape[0]] = block.topk(min(self.cfg.prior_topk, len(new_ids)), dim=1).values.mean(1).cpu().numpy()
        return prior

    def _item_stats(self, st_idx, st_day, st_n, st_psum, *, cutoff: int) -> dict:
        n = self.n_items
        before = st_day < cutoff
        # first sale day, over transactions before the shop clock only (equivalent to the notebook, which
        # compares first_seen < cutoff over all rows, but never reads the future)
        first_seen = np.full(n + 1, 10 ** 9, dtype="int64")
        np.minimum.at(first_seen, st_idx[before], st_day[before])

        pop_all = np.bincount(st_idx[before], weights=st_n[before], minlength=n + 1)
        recent = before & (st_day >= cutoff - 7)
        pop_recent = np.bincount(st_idx[recent], weights=st_n[recent], minlength=n + 1)
        price_sum = np.bincount(st_idx[before], weights=st_psum[before], minlength=n + 1)
        price = np.where(pop_all > 0, price_sum / np.maximum(pop_all, 1), np.nan)
        price = np.where(np.isnan(price), np.nanmedian(price), price).clip(1e-4)
        age = np.where(first_seen < cutoff, cutoff - first_seen, -1)

        inactive = None
        if self.serving["active_days"]:
            window = (st_day < cutoff) & (st_day >= cutoff - self.serving["active_days"])
            active = np.bincount(st_idx[window], minlength=n + 1) > 0
            inactive = torch.tensor(~active, device=self.device)

        cold_pool = np.where(first_seen[1:] >= cutoff)[0] + 1   # no sale before the clock: truly cold
        prior = self._launch_prior(first_seen, cutoff)
        if len(cold_pool):
            mean, std = prior[cold_pool].mean(), prior[cold_pool].std() + 1e-6
        else:
            mean, std = 0.0, 1.0
        prior_z = (prior - mean) / std
        cold_pool_t = torch.from_numpy(cold_pool).to(self.device)
        keep = lambda order: [int(i) for i in order if i != 0]  # noqa: E731
        return {
            "cold_pool_t": cold_pool_t, "cold_pool_vecs": self.content_t[cold_pool_t],
            "cold_prior_z_t": torch.tensor(prior_z[cold_pool], device=self.device), "prior_z": prior_z, "inactive_t": inactive,
            "log_recent_t": torch.tensor(np.log1p(pop_recent), dtype=torch.float32, device=self.device),
            "pop_all": pop_all, "pop_recent": pop_recent, "price": price, "age": age.astype("float64"),
            "seen": (first_seen < cutoff).astype("float64"),
            "recent_ranked": keep(np.argsort(-pop_recent, kind="stable"))[: self.cfg.recent_k],
            "popular_ranked": keep(np.argsort(-pop_all, kind="stable"))[: self.cfg.popular_k],
            "new_pool": np.where((first_seen < cutoff) & (first_seen >= cutoff - self.cfg.new_days))[0],
            "first_seen": first_seen,
        }
