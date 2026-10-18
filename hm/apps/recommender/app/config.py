from datetime import date
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="DATN_", extra="ignore")

    data_dir: Path = Path("/data")
    # Serving bundle written by hm/scripts/export_serving_bundle.py: tower.pt, reranker_lgbm.txt, items.parquet,
    # {text,image}_embeddings.npy, item_daily_counts.parquet (+ optional shop_item_ids.txt).
    hm_dir: str = "hm/serving"
    hm_shop_ids: str = "hm/serving/shop_item_ids.txt"  # optional: article_ids that exist in the shop (one per line)
    hm_as_of: date = date(2020, 9, 16)  # the shop's clock (= test cutoff of the thesis)
    hm_cold_every: int = 0  # 0 = best overall accuracy; 10/5 reserve slots for never-sold items
    hm_model_version: str = "hm_v1_tower_refit+lgbm_24f"

    device: str = "auto"
    max_k: int = 50
    max_history: int = 50

    @property
    def hm_path(self) -> Path:
        return self.data_dir / self.hm_dir

    @property
    def hm_shop_ids_path(self) -> Path:
        return self.data_dir / self.hm_shop_ids


settings = Settings()
