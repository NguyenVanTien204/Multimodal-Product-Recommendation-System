"""Tính các số EDA của mục 2.4 chỉ từ tập hm_v1 (items.parquet và bốn bảng giao dịch train, rerank_train, valid, test).

Chạy: .venv/Scripts/python docs/LuanVan/images/2.4/eda_stats.py   (cần polars, numpy)
Ghi eda_stats.json (dùng cho make_figures.py) và in các số dùng trong văn bản mục 2.4.5.
Không đọc item_daily_counts.parquet hay bất kỳ nguồn nào ngoài hm_v1.
"""
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[3] / "data" / "hm"

items = pl.read_parquet(DATA / "items.parquet")
frames = {n: pl.read_parquet(DATA / f"{n}.parquet") for n in ("train", "rerank_train", "valid", "test")}
tx = pl.concat(list(frames.values()))
train = frames["train"]
n_catalog = items.height
start, end = tx["t_dat"].min(), tx["t_dat"].max()
out = {"catalog": n_catalog, "transactions": tx.height, "start": str(start), "end": str(end)}
facts = {}

# ---- Số sản phẩm có bán mỗi tuần (bỏ tuần dở ở hai đầu) ----
weekly = (tx.group_by(pl.col("t_dat").dt.truncate("1w").alias("week"))
          .agg(pl.col("article_id").n_unique().alias("active")).sort("week"))
weekly = weekly.filter((pl.col("week") >= start) & (pl.col("week") + timedelta(days=6) <= end))
out["weekly"] = [[str(w), int(a)] for w, a in zip(weekly["week"], weekly["active"])]
out["weekly_mean"] = float(weekly["active"].mean())

# ---- Đuôi dài: tổng số lần mua mỗi sản phẩm trong lịch sử huấn luyện (cả sản phẩm chưa được mua lần nào) ----
cnt = train.group_by("article_id").agg(total=pl.len())
totals = (items.select(pl.col("item_id").alias("article_id")).join(cnt, on="article_id", how="left")
          .with_columns(pl.col("total").fill_null(0))["total"].to_numpy().astype(float))
srt = np.sort(totals)
cum = np.concatenate([[0], np.cumsum(srt)]) / srt.sum()
x = np.linspace(0, 1, len(cum))
pick = np.unique(np.concatenate([np.linspace(0, len(cum) - 1, 400).astype(int), np.arange(len(cum) - 2000, len(cum))]))
out["lorenz"] = [[float(x[i]), float(cum[i])] for i in pick]
out["gini_top_share"] = {str(p): float(srt[::-1][: int(round(len(srt) * p / 100))].sum() / srt.sum()) for p in (1, 5, 10, 20)}
out["sales_bins"] = {"0 lần": float((totals == 0).mean()), "1–9 lần": float(((totals >= 1) & (totals < 10)).mean()),
                     "10–99 lần": float(((totals >= 10) & (totals < 100)).mean()), "từ 100 lần": float((totals >= 100).mean())}
n = len(srt)
facts["gini"] = float(1 - 2 * np.trapz(cum, x))
facts["items_bought_in_train"] = int((totals > 0).sum())
facts["mean_per_item_all_catalog"] = float(totals.mean())
facts["median_per_bought_item"] = float(np.median(totals[totals > 0]))

# ---- Vòng đời: doanh số tích lũy theo tuổi của sản phẩm "ra mắt" (lần mua đầu tiên sau ngày đầu của dữ liệu) ----
first = tx.group_by("article_id").agg(first_seen=pl.col("t_dat").min(), last_seen=pl.col("t_dat").max())
dd = tx.join(first.select("article_id", "first_seen"), on="article_id").with_columns(
    (pl.col("t_dat") - pl.col("first_seen")).dt.total_days().alias("age"))
launched = dd.filter(pl.col("first_seen") > start)
by_age = launched.group_by("age").agg(pl.len().alias("n")).sort("age")
cdf = by_age["n"].cum_sum().to_numpy() / by_age["n"].sum()
ages = by_age["age"].to_numpy()
out["age_curve"] = [[int(a), float(100 * c)] for a, c in zip(ages, cdf) if a <= 365]
out["age_marks"] = {str(a): float(100 * cdf[np.searchsorted(ages, a, side="right") - 1]) for a in (7, 28, 90, 180)}
facts["launched_items"] = int(launched["article_id"].n_unique())
# Tỉ trọng giao dịch mỗi tuần thuộc sản phẩm ra mắt trong vòng 28 ngày
wk = (dd.with_columns(pl.col("t_dat").dt.truncate("1w").alias("week"),
                      ((pl.col("first_seen") > start) & (pl.col("age") <= 28)).alias("new28"))
      .group_by("week").agg(share=pl.col("new28").mean()).sort("week"))
wk = wk.filter((pl.col("week") >= start + timedelta(days=28)) & (pl.col("week") + timedelta(days=6) <= end))
facts["new28_weekly_share_mean"] = float(wk["share"].mean())

# ---- Tính "tươi", độ phổ biến và cold của sản phẩm đích ở từng cửa sổ (chỉ dùng giao dịch trước mốc) ----
windows = {}
for name in ("rerank_train", "valid", "test"):
    tgt = frames[name]
    c = tgt["t_dat"].min()
    before = tx.filter(pl.col("t_dat") < c)
    r = {"start": str(c), "events": tgt.height}
    for d in (7, 14, 28, 56):
        recent = set(before.filter(pl.col("t_dat") >= c - timedelta(days=d))["article_id"].unique().to_list())
        r[f"sold_prev_{d}d"] = float(tgt["article_id"].is_in(list(recent)).mean())
    # độ phổ biến: top-1000 toàn thời gian và top-1000 theo 7 ngày gần nhất
    allt = before.group_by("article_id").agg(n=pl.len()).sort("n", descending=True).head(1000)["article_id"].to_list()
    r["top1000_alltime_share"] = float(tgt["article_id"].is_in(allt).mean())
    r7 = (before.filter(pl.col("t_dat") >= c - timedelta(days=7)).group_by("article_id").agg(n=pl.len())
          .sort("n", descending=True).head(1000)["article_id"].to_list())
    r["top1000_7d_share"] = float(tgt["article_id"].is_in(r7).mean())
    # cold: sản phẩm chưa có trong lịch sử huấn luyện của tower; chưa có giao dịch nào trước mốc
    r["unseen_by_train"] = float((~tgt["article_id"].is_in(train["article_id"].unique().to_list())).mean())
    r["never_before_window"] = float((~tgt["article_id"].is_in(before["article_id"].unique().to_list())).mean())
    # mua lại: cặp (khách, sản phẩm) đã xuất hiện trước mốc
    pairs = before.select("customer_id", "article_id").unique().with_columns(pl.lit(True).alias("seen"))
    tp = tgt.select("customer_id", "article_id").unique().join(pairs, on=["customer_id", "article_id"], how="left")
    r["repeat_pair_share"] = float(tp["seen"].is_not_null().mean())
    # khách có mua trong cửa sổ
    r["buyers"] = tgt["customer_id"].n_unique()
    per = tgt.group_by("customer_id").agg(k=pl.col("article_id").n_unique())
    r["items_per_buyer_mean"] = float(per["k"].mean())
    r["items_per_buyer_median"] = float(per["k"].median())
    windows[name] = r
facts["windows"] = windows
out["sold_before_test"] = {"days": [7, 14, 28, 56], "pct": [100 * windows["test"][f"sold_prev_{d}d"] for d in (7, 14, 28, 56)]}

# ---- Khách ----
per_c = train.group_by("customer_id").agg(n=pl.len(), days=pl.col("t_dat").n_unique())
facts["customers"] = train["customer_id"].n_unique()
facts["train_purchases_mean"] = float(per_c["n"].mean())
facts["train_purchases_median"] = float(per_c["n"].median())
gaps = (train.select("customer_id", "t_dat").unique().sort("customer_id", "t_dat")
        .with_columns(pl.col("t_dat").diff().over("customer_id").dt.total_days().alias("gap")).drop_nulls("gap"))
facts["median_gap_days"] = float(gaps["gap"].median())
facts["buyer_share_test"] = windows["test"]["buyers"] / facts["customers"]

# ---- Thời vụ: số giao dịch theo tháng ----
m = (tx.group_by(pl.col("t_dat").dt.truncate("1mo").alias("m")).agg(n=pl.len()).sort("m"))
facts["monthly"] = [[str(a)[:7], int(b)] for a, b in zip(m["m"], m["n"])]

# ---- Danh mục: biến thể màu ----
it = items.with_columns((pl.col("item_id").cast(pl.Utf8).str.slice(0, 7)).alias("pcode"))
g = it.group_by("pcode").agg(k=pl.len())
facts["product_codes"] = g.height
facts["mean_colours_per_code"] = float(g["k"].mean())
facts["share_items_in_multicolour_code"] = float(it.join(g, on="pcode")["k"].ge(2).mean())
desc = it.filter(pl.col("detail_desc").is_not_null())
dup = desc.group_by("detail_desc").agg(k=pl.len())
facts["share_items_with_duplicate_desc"] = float(desc.join(dup, on="detail_desc")["k"].ge(2).sum() / it.height)

out["facts"] = facts
(HERE / "eda_stats.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf8")
slim = {k: out[k] for k in ("catalog", "transactions", "start", "end", "weekly_mean", "gini_top_share", "sales_bins", "age_marks")}
slim["facts"] = facts
print(json.dumps(slim, ensure_ascii=False, indent=1))
