"""The 24-column feature matrix the LightGBM reranker scores. Column order == FEATURES_V2."""
from __future__ import annotations

import numpy as np
import torch

from .config import FEATURES_V2, SOURCES


class Featurization:
    def _featurize(self, b: dict, i: int, items_arr, hist_full: list[int], sources: dict[str, list[int]]):
        """(len(items), 24) feature matrix for one user + raw tower scores. Column order == FEATURES_V2."""
        st = self.stats
        items_arr = np.asarray(items_arr, dtype="int64")
        t = torch.from_numpy(items_arr).to(self.device)
        raw = b["scores"][i, t]
        z = ((raw - b["mu"][i]) / b["sd"][i]).cpu().numpy()
        higher = (self.n_items + 1 - torch.searchsorted(b["sorted"][i], raw, right=True)).cpu().numpy()
        content_anchor = (self.content_t[t] @ b["anchor3"][i]).cpu().numpy()
        content_mean = (self.content_t[t] @ b["anchor_all"][i]).cpu().numpy()
        flags = [np.isin(items_arr, np.asarray(sources[name], dtype="int64")).astype("float32") for name in SOURCES]

        hist = np.asarray(hist_full, dtype="int64")
        hist_counts = np.bincount(hist, minlength=self.n_items + 1) if len(hist) else np.zeros(self.n_items + 1, dtype="int64")
        recent_hist = hist[-self.cfg.maxlen:]
        affinity = {}
        for name, codes in self.attr.items():
            share = np.bincount(codes[recent_hist], minlength=codes.max() + 1) / max(len(recent_hist), 1) if len(recent_hist) else np.zeros(codes.max() + 1)
            affinity[name] = share[codes[items_arr]]
        same_type_last = (self.attr["type"][items_arr] == self.attr["type"][hist[-1]]).astype("float32") if len(hist) else np.zeros(len(items_arr), dtype="float32")
        user_price = st["price"][recent_hist].mean() if len(recent_hist) else np.median(st["price"])

        pop_all, pop_recent = st["pop_all"][items_arr], st["pop_recent"][items_arr]
        columns = {
            "tower_z": z, "tower_logrank": np.log1p(higher), "log_pop_all": np.log1p(pop_all), "log_pop_recent": np.log1p(pop_recent),
            "recent_share": pop_recent / (pop_all + 1.0), "content_anchor": content_anchor, "content_mean": content_mean,
            "from_tower": flags[0], "from_recent": flags[1], "from_repeat": flags[2], "from_new": flags[3], "from_content": flags[4],
            "from_popular": flags[5], "from_cold": flags[6], "launch_prior": st["prior_z"][items_arr],
            "is_cold": (self.degree[items_arr] == 0).astype("float32"), "repeat_count": np.log1p(hist_counts[items_arr]),
            "age_days": np.clip(st["age"][items_arr], -1, 800) / 100.0, "seen_before": st["seen"][items_arr],
            "type_aff": affinity["type"], "dept_aff": affinity["dept"], "colour_aff": affinity["colour"], "same_type_last": same_type_last,
            "log_price_ratio": np.log(st["price"][items_arr] / user_price),
        }
        matrix = np.column_stack([columns[name] for name in FEATURES_V2]).astype("float32")
        return matrix, raw.cpu().numpy()
