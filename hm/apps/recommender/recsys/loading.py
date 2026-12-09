"""Reading the serving bundle: item vectors, content matrix, attribute codes and daily sales counts."""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F

from .config import HMConfig, date_to_day


class ArtifactLoading:
    # ---------------------------------------------------------------- loading
    @classmethod
    def from_artifacts(
        cls,
        *,
        tower_path: Path,
        ranker_path: Path,
        items_path: Path,
        text_path: Path,
        image_path: Path,
        daily_counts_path: Path,
        as_of: dt.date = dt.date(2020, 9, 16),
        device: str = "cpu",
        config: HMConfig = HMConfig(),
    ) -> "HMRecommender":
        import lightgbm as lgb

        dev = torch.device(device)
        items = pl.read_parquet(items_path)
        item_ids = items["item_id"].to_list()
        n = len(item_ids)

        text_raw = np.load(text_path).astype("float32")
        image_raw = np.load(image_path).astype("float32")
        if text_raw.shape[0] != n or image_raw.shape[0] != n:
            raise ValueError(f"embeddings rows {text_raw.shape[0]}/{image_raw.shape[0]} != {n} items")

        ckpt = torch.load(tower_path, map_location="cpu", weights_only=False, mmap=True)
        if list(map(str, ckpt["item_ids"])) != item_ids:
            raise ValueError("tower checkpoint item order differs from items.parquet")
        table = cls._item_table(ckpt, text_raw, image_raw)
        degree = np.asarray(ckpt["degree"], dtype="float64")

        content = cls._content_matrix(text_raw, image_raw)   # after the table: it needs the raw (un-renormalised) vectors
        del text_raw, image_raw

        def codes(column: str) -> np.ndarray:
            c = items[column].fill_null("").cast(pl.Categorical).to_physical().to_numpy().astype("int64") + 1
            return np.concatenate([[0], c])

        attr = {"type": codes("product_type_name"), "dept": codes("department_name"), "colour": codes("colour_group_name")}

        vocab = {item_id: i + 1 for i, item_id in enumerate(item_ids)}
        counts = (
            pl.read_parquet(daily_counts_path)
            .with_columns(pl.col("article_id").replace_strict(vocab, default=0).alias("idx"))
            .filter(pl.col("idx") > 0)
        )
        arrays = (
            counts["idx"].to_numpy(),
            counts["t_dat"].cast(pl.Int32).to_numpy(),
            counts["n"].to_numpy().astype("float64"),
            counts["price_sum"].to_numpy().astype("float64"),
        )
        return cls(
            item_ids=item_ids, table=table, degree=degree, serving=ckpt.get("serving") or {}, content=content,
            attr_codes=attr, counts=arrays, booster=lgb.Booster(model_file=str(ranker_path)),
            as_of_day=date_to_day(as_of), device=dev, config=config,
        )

    @staticmethod
    def _content_matrix(text_raw: np.ndarray, image_raw: np.ndarray) -> np.ndarray:
        """normalize(normalize(text) + normalize(image)) with a zero padding row first; in place to keep peak RAM low."""
        content = np.zeros((text_raw.shape[0] + 1, text_raw.shape[1]), dtype="float32")
        for part in (text_raw, image_raw):
            part /= np.linalg.norm(part, axis=1, keepdims=True).clip(1e-8)
            content[1:] += part
        content[1:] /= np.linalg.norm(content[1:], axis=1, keepdims=True).clip(1e-8)
        return content

    @staticmethod
    def _item_table(ckpt: dict, text_raw: np.ndarray, image_raw: np.ndarray) -> torch.Tensor:
        """Same maths as Tower.item_table() in notebook 02/03, from the raw state dict (no nn.Module, no 2x216 MB buffers)."""
        s = ckpt["state"]
        modality = ckpt.get("modality", "multimodal")
        pad = lambda m: torch.cat([torch.zeros(1, m.shape[1]), m])  # noqa: E731  (projections have no bias)
        with torch.no_grad():
            id_vectors = torch.sigmoid(s["id_gate"]) * s["id.weight"] * s["id_keep"]
            text_part = pad(torch.from_numpy(text_raw) @ s["text_proj.weight"].T)
            image_part = pad(torch.from_numpy(image_raw) @ s["image_proj.weight"].T)
            if modality == "id":
                vectors = id_vectors
            elif modality == "text":
                vectors = text_part
            elif modality == "image":
                vectors = image_part
            else:
                vectors = id_vectors + text_part + torch.sigmoid(s["image_gate"]) * image_part
            return F.normalize(vectors, dim=1)
