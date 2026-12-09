"""Sinh bộ notebook "reranker lab" (notebooks/05..09): LightGBM rút gọn đặc trưng + 3 kiến trúc khác + notebook tổng hợp.

Tất cả dùng CHUNG: nhóm ứng viên/đặc trưng của notebook 03 (cache `rerank_groups.pkl`), hàm chỉ số lấy nguyên văn từ notebook 03
(trích bằng ast để không lệch), giao thức (fit selection + dừng sớm valid -> số valid; refit selection+valid -> số test) và
bootstrap ghép cặp theo khách. Kết quả mỗi mô hình lưu thành `docs/results/lab/<tên>.json` để notebook 09 gộp lại.

Không đụng tới notebook 00..04 (chúng là nguồn chính thức). Chạy lại script này sẽ ghi đè 05..09:

    python scripts/build_hm_rerank_lab_notebooks.py
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

NOTEBOOKS = Path(__file__).resolve().parents[1] / "notebooks"
NB03 = NOTEBOOKS / "03_hm_reranking_evaluation.ipynb"

# --------------------------------------------------------------------------------------------------------------------
# Phần chung
# --------------------------------------------------------------------------------------------------------------------
SETUP = r'''
import json
import math
import os
import pickle
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

QUICK = os.getenv("HM_LAB_QUICK", "0") == "1"   # chạy thử nhanh: ít nhóm, 1 seed, vài vòng (số liệu KHÔNG dùng để báo cáo)
SEEDS = 1 if QUICK else int(os.getenv("HM_LAB_SEEDS", "3"))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

FEATURES_V2 = ["tower_z", "tower_logrank", "log_pop_all", "log_pop_recent", "recent_share", "content_anchor", "content_mean",
               "from_tower", "from_recent", "from_repeat", "from_new", "from_content", "from_popular",
               "is_cold", "repeat_count", "age_days", "seen_before", "type_aff", "dept_aff", "colour_aff", "same_type_last",
               "log_price_ratio", "from_cold", "launch_prior"]
# 7 cờ "món này do kênh ứng viên nào chọn" - ablation E14 (docs/03_experiments_and_results.md): bỏ đi không mất gì ở mọi chỉ số.
SOURCE_FLAGS = ["from_tower", "from_recent", "from_repeat", "from_new", "from_content", "from_popular", "from_cold"]
COMPACT_15 = ["tower_z", "tower_logrank", "log_pop_all", "log_pop_recent", "recent_share", "content_anchor", "content_mean",
              "from_repeat", "repeat_count", "age_days", "type_aff", "dept_aff", "colour_aff", "log_price_ratio", "launch_prior"]
FEATURE_SETS = {"full24": list(FEATURES_V2), "pruned17": [f for f in FEATURES_V2 if f not in SOURCE_FLAGS], "compact15": COMPACT_15}
FEATURE_SET = os.getenv("HM_LAB_FEATURES", "pruned17")   # full24 | pruned17 | compact15 | danh sách tên cột cách nhau bằng dấu phẩy
if FEATURE_SET not in FEATURE_SETS:
    custom = [n.strip() for n in FEATURE_SET.split(",") if n.strip()]
    assert custom and all(n in FEATURES_V2 for n in custom), f"đặc trưng không hợp lệ: {FEATURE_SET}"
    FEATURE_SETS["custom"], FEATURE_SET = custom, "custom"

def cols_of(feature_set):
    return [FEATURES_V2.index(n) for n in FEATURE_SETS[feature_set]]

ROOT = next((p for p in [Path.cwd(), *Path.cwd().parents] if (p / "notebooks").is_dir()), None)
DATA_DIR = Path(os.getenv("HM_DATA_DIR") or (ROOT / "data" / "hm" if ROOT else "/kaggle/input/datasets/hoho0111/hm-dataset-filled"))
RESULTS_DIR = Path(os.getenv("HM_LAB_RESULTS") or (ROOT / "docs" / "results" / "lab" if ROOT else "/kaggle/working/hm_lab"))
if QUICK:
    RESULTS_DIR = RESULTS_DIR / "quick"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
print(f"device={DEVICE} | quick={QUICK} | seeds={SEEDS} | feature_set={FEATURE_SET} ({len(cols_of(FEATURE_SET))} đặc trưng) | kết quả -> {RESULTS_DIR}")
'''

LOAD_GROUPS = r'''
# Nhóm ứng viên = với mỗi khách: union ~1.000 item + ma trận 24 đặc trưng + nhãn (item thật sự được mua tuần sau).
# Cache do notebook 03 xuất ra (HM_EXPORT_GROUPS=1) hoặc tự dựng ở đây bằng cách chạy lại các cell dựng nhóm của notebook 03
# (cần HM_DATA_DIR và HM_RETRIEVAL_DIR trỏ tới best_retrieval.pt + best_retrieval_refit.pt; ~5-8 phút trên GPU).
SEED = 20260922
CACHE_CANDIDATES = [Path(p) for p in (os.getenv("HM_GROUPS_CACHE"), DATA_DIR / "rerank_groups.pkl",
                                      "/kaggle/working/rerank_groups.pkl", "rerank_groups.pkl") if p]

def slim(groups):
    return [{"user": g["user"], "items": np.asarray(g["items"], dtype="int32"), "x": np.asarray(g["x"], dtype="float32"),
             "truth": sorted(g["truth"])} for g in groups]

def build_groups_from_notebook_03():
    paths = [Path("03_hm_reranking_evaluation.ipynb")] + ([ROOT / "notebooks" / "03_hm_reranking_evaluation.ipynb"] if ROOT else [])
    nb03 = next((p for p in paths if p.is_file()), None)
    if nb03 is None:
        raise FileNotFoundError("Không thấy rerank_groups.pkl và cũng không thấy notebook 03 để dựng lại. Chạy notebook 03 với HM_EXPORT_GROUPS=1 trước.")
    os.environ.setdefault("HM_DATA_DIR", str(DATA_DIR))
    assert os.getenv("HM_RETRIEVAL_DIR"), "đặt HM_RETRIEVAL_DIR = thư mục chứa best_retrieval.pt và best_retrieval_refit.pt"
    os.environ.setdefault("HM_RERANK_DIR", str(RESULTS_DIR / "_nb03_tmp"))
    cells = json.loads(nb03.read_text(encoding="utf-8"))["cells"]
    ns = {"__name__": "__build_groups__"}
    for i, cell in enumerate(cells[:17]):          # tới hết các hàm chỉ số; bỏ cell 12 (nó dựng thêm bộ sampled 1+99, không cần ở đây)
        if cell["cell_type"] == "code" and i != 12:
            exec(compile("".join(cell["source"]), f"<nb03 cell {i}>", "exec"), ns)
    build, towers = ns["build_window"], ns["towers"]
    train, selection, valid, test = ns["train"], ns["selection"], ns["valid"], ns["test"]
    g_sel, _ = build("selection", train, selection, towers["base"])
    g_val, _ = build("valid", {u: train.get(u, []) + selection.get(u, []) for u in valid}, valid, towers["base"])
    g_test, _ = build("test", {u: train.get(u, []) + selection.get(u, []) + valid.get(u, []) for u in test}, test, towers["refit"])
    return {"selection": slim(g_sel), "valid": slim(g_val), "test": slim(g_test), "features": ns["FEATURES_V2"], "seed": ns["SEED"]}

cache_file = next((p for p in CACHE_CANDIDATES if p.is_file()), None)
if cache_file is None:
    t0 = time.time()
    payload = build_groups_from_notebook_03()
    cache_file = CACHE_CANDIDATES[0] if CACHE_CANDIDATES else Path("rerank_groups.pkl")
    try:
        cache_file.write_bytes(pickle.dumps(payload, protocol=4))
    except OSError:
        cache_file = Path("rerank_groups.pkl"); cache_file.write_bytes(pickle.dumps(payload, protocol=4))
    print(f"đã dựng nhóm ứng viên trong {time.time() - t0:.0f}s -> {cache_file}")
else:
    payload = pickle.loads(cache_file.read_bytes())
    print("nạp nhóm ứng viên từ", cache_file)

assert payload["features"] == FEATURES_V2, "thứ tự đặc trưng trong cache khác notebook này"
SEED = payload.get("seed", SEED)
to_groups = lambda gs: [{**g, "truth": set(g["truth"])} for g in gs]
train_groups, valid_groups, test_groups = (to_groups(payload[k]) for k in ("selection", "valid", "test"))
del payload
if QUICK:
    train_groups, valid_groups, test_groups = train_groups[:300], valid_groups[:200], test_groups[:200]
print(f"nhóm selection/valid/test: {len(train_groups)}/{len(valid_groups)}/{len(test_groups)} | "
      f"ứng viên/khách ≈ {np.mean([len(g['items']) for g in train_groups]):.0f} | khách có ≥1 dương trong union (dùng để train): "
      f"{sum(bool(g['truth'] & set(g['items'].tolist())) for g in train_groups)}/{len(train_groups)}")
'''

PROTOCOL = r'''
# ---- hàm chỉ số: trích nguyên văn từ notebook 03 (không viết lại) ----
@@METRIC_FUNCTIONS@@

def evaluate(groups, scorer):
    targets = {g["user"]: g["truth"] for g in groups}
    per_user = per_user_metrics(rank_groups(groups, scorer), targets)
    return per_user, summarize(per_user)

def paired_ci(a, b, n_boot=2000, seed=0):
    """Chênh lệch trung bình (a - b) theo khách + CI95 bootstrap ghép cặp theo khách."""
    users = sorted(set(a) & set(b))
    diff = np.asarray([a[u] - b[u] for u in users], dtype="float64")
    rng = np.random.default_rng(seed)
    boots = np.asarray([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(n_boot)])
    return {"mean": float(diff.mean()), "lo": float(np.percentile(boots, 2.5)), "hi": float(np.percentile(boots, 97.5))}

PER_USER_KEYS = ((12, "hit"), (12, "ndcg"), (100, "hit"))
RERUN = os.getenv("HM_LAB_RERUN", "0") == "1"   # mặc định dùng lại kết quả đã lưu (cùng tên, cùng số seed, cùng chế độ quick)

def run_model(name, fit_model, cols, seeds=SEEDS):
    """Giao thức của notebook 03, lặp theo seed. fit_model(fit_groups, cols, seed, valid_groups=None, budget=None) -> (scorer, best_budget).
    valid_groups != None: dừng sớm theo NDCG@12 trên valid; ngược lại huấn luyện đúng `budget` vòng/epoch (refit)."""
    saved = load_result(name)
    if saved and not RERUN and saved.get("seeds") == seeds and saved.get("quick") == QUICK:
        print(f"[{name}] nạp kết quả đã lưu ({RESULTS_DIR / (name + '.json')}); đặt HM_LAB_RERUN=1 để huấn luyện lại.")
        return saved
    runs, info = {"valid": [], "test": []}, []
    for s in range(seeds):
        seed, t0 = SEED + s, time.time()
        print(f"[{name}] seed {s + 1}/{seeds}: đang huấn luyện (fit + dừng sớm, rồi refit) - dòng kết quả hiện sau khi xong seed này...", flush=True)
        scorer, best = fit_model(train_groups, cols, seed, valid_groups=valid_groups)
        runs["valid"].append(evaluate(valid_groups, scorer))
        refit, _ = fit_model(train_groups + valid_groups, cols, seed, budget=max(math.ceil(best * 1.1), 3))
        runs["test"].append(evaluate(test_groups, refit))
        info.append({"seed": seed, "best": int(best), "seconds": round(time.time() - t0, 1)})
        print(f"[{name}] seed {s}: best={best} | valid Hit@12 {runs['valid'][-1][1]['HitRate@12']:.4f} NDCG@12 {runs['valid'][-1][1]['NDCG@12']:.4f} | "
              f"test Hit@12 {runs['test'][-1][1]['HitRate@12']:.4f} NDCG@12 {runs['test'][-1][1]['NDCG@12']:.4f} | {info[-1]['seconds']}s", flush=True)
    result = {"name": name, "features": [FEATURES_V2[c] for c in cols], "n_features": len(cols), "info": info, "quick": QUICK, "seeds": seeds, "per_user": {}}
    for split, rs in runs.items():
        result[split] = {k: float(np.mean([r[1][k] for r in rs])) for k in rs[0][1] if k != "evaluated_users"}
        result[split]["seed_std_Hit@12"] = float(np.std([r[1]["HitRate@12"] for r in rs]))
        for k, metric in PER_USER_KEYS:
            result["per_user"][f"{split}_{metric}@{k}"] = {u: float(np.mean([r[0][k][metric][u] for r in rs])) for u in rs[0][0][k][metric]}
    (RESULTS_DIR / f"{name}.json").write_text(json.dumps(result), encoding="utf-8")
    return result

def load_result(name):
    path = RESULTS_DIR / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None

def compare(result, reference, label=None):
    """Bảng chênh lệch result - reference (valid/test x Hit@12, NDCG@12, Hit@100) với CI95 ghép cặp."""
    rows = {}
    for split in ("valid", "test"):
        for k, metric in PER_USER_KEYS:
            key = f"{split}_{metric}@{k}"
            rows[key] = paired_ci(result["per_user"][key], reference["per_user"][key])
    print(f"\n{label or result['name']} - {reference['name']} (bootstrap ghép cặp theo khách, CI95):")
    for key, d in rows.items():
        mark = "  <- có ý nghĩa" if d["lo"] > 0 or d["hi"] < 0 else ""
        print(f"  {key:<14} {d['mean']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]{mark}")
    return rows

def show(results):
    print(f"{'mô hình':<26}{'#đtr':>5}  {'valid Hit@12':>12}{'valid NDCG@12':>14}  {'test Hit@12':>11}{'test NDCG@12':>13}{'test Hit@100':>13}{'std seed':>9}")
    for r in results:
        print(f"{r['name']:<26}{r['n_features']:>5}  {r['valid']['HitRate@12']:>12.4f}{r['valid']['NDCG@12']:>14.4f}  "
              f"{r['test']['HitRate@12']:>11.4f}{r['test']['NDCG@12']:>13.4f}{r['test']['HitRate@100']:>13.4f}{r['test']['seed_std_Hit@12']:>9.4f}")

# Tiêu chí "cải thiện đáng kể" đặt trước khi chạy thử nghiệm kiến trúc (test, ghép cặp theo khách, trung bình các seed):
#   cận dưới CI95 của dNDCG@12 > 0  VÀ  dHit@12 >= +0.005  VÀ  dHit@12 cùng dấu (dương) trên valid.
CRITERION = {"ndcg12_ci_lo_gt": 0.0, "hit12_min_gain": 0.005}

def verdict(result, reference):
    d = compare(result, reference)
    v = {"ndcg12_ci_lo_gt_0": d["test_ndcg@12"]["lo"] > CRITERION["ndcg12_ci_lo_gt"],
         "hit12_gain_ge_0.005": d["test_hit@12"]["mean"] >= CRITERION["hit12_min_gain"],
         "hit12_same_sign_on_valid": d["valid_hit@12"]["mean"] > 0}
    v["cải_thiện_đáng_kể"] = all(v.values())
    print("\nkết luận theo tiêu chí đặt trước:", v)
    if QUICK:
        print("!!! HM_LAB_QUICK=1: chỉ 200 khách, 1 seed, vài vòng - kết luận trên KHÔNG có giá trị, chỉ để kiểm tra code chạy được.")
    return v
'''

LGBM = r'''
import lightgbm as lgb

# Siêu tham số y hệt notebook 03 (LambdaRank, NDCG@12).
LGB_PARAMS = dict(objective="lambdarank", metric="ndcg", ndcg_eval_at=[12], learning_rate=0.05, num_leaves=63, min_data_in_leaf=50,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=int(os.getenv("HM_LAB_THREADS", "8")))

def stack_groups(groups, cols):
    kept = [g for g in groups if g["truth"] & set(g["items"].tolist())]   # nhóm không có dương trong union bị bỏ khi train (như notebook 03)
    X = np.concatenate([g["x"][:, cols] for g in kept])
    y = np.concatenate([np.isin(g["items"], list(g["truth"])).astype("float32") for g in kept])
    return X, y, [len(g["items"]) for g in kept]

class LGBMScorer:
    def __init__(self, booster, cols):
        self.booster, self.cols = booster, cols
    def predict(self, X):
        return self.booster.predict(X[:, self.cols], num_iteration=self.booster.best_iteration or None)

def fit_lgbm(fit_groups, cols, seed, valid_groups=None, budget=None):
    X, y, sizes = stack_groups(fit_groups, cols)
    params = {**LGB_PARAMS, "seed": seed}
    train_set = lgb.Dataset(X, label=y, group=sizes)
    if valid_groups is not None:
        Xv, yv, sv = stack_groups(valid_groups, cols)
        booster = lgb.train(params, train_set, num_boost_round=60 if QUICK else 1500, valid_sets=[lgb.Dataset(Xv, label=yv, group=sv)],
                            callbacks=[lgb.early_stopping(60, verbose=False)])
        return LGBMScorer(booster, cols), (booster.best_iteration or booster.current_iteration())
    return LGBMScorer(lgb.train(params, train_set, num_boost_round=budget), cols), budget

def ensure_lightgbm(feature_set):
    """LightGBM trên cùng bộ đặc trưng - mốc so sánh. Tính một lần rồi lưu, các notebook sau dùng lại."""
    name = f"lightgbm_{feature_set}"
    return load_result(name) or run_model(name, fit_lgbm, cols_of(feature_set))
'''

NN = r'''
# ---- khung huấn luyện chung cho các kiến trúc nơ-ron: loss listwise (softmax trên cả danh sách ứng viên của một khách) ----
NN_BATCH_GROUPS = int(os.getenv("HM_LAB_BATCH_GROUPS", "8"))   # số khách mỗi bước; giảm nếu hết VRAM (Set-Transformer: 8 khách x 1000 token)

class NNScorer:
    """Cùng giao diện predict(X) với LightGBM: X là cả danh sách ứng viên của MỘT khách (n, 24)."""
    def __init__(self, model, cols, mean, std):
        self.model, self.cols, self.mean, self.std = model, cols, mean, std
    @torch.no_grad()
    def predict(self, X):
        self.model.eval()
        x = torch.tensor((X[:, self.cols] - self.mean) / self.std, dtype=torch.float32, device=DEVICE)[None]
        return self.model(x, torch.zeros(x.shape[:2], dtype=torch.bool, device=DEVICE))[0].cpu().numpy()

def make_batches(groups, cols, mean, std, shuffle, rng):
    order = rng.permutation(len(groups)) if shuffle else np.arange(len(groups))
    for start in range(0, len(order), NN_BATCH_GROUPS):
        chunk = [groups[i] for i in order[start:start + NN_BATCH_GROUPS]]
        n = max(len(g["items"]) for g in chunk)
        x = np.zeros((len(chunk), n, len(cols)), dtype="float32")
        y = np.zeros((len(chunk), n), dtype="float32")
        pad = np.ones((len(chunk), n), dtype=bool)
        for b, g in enumerate(chunk):
            k = len(g["items"])
            x[b, :k] = (g["x"][:, cols] - mean) / std
            y[b, :k] = np.isin(g["items"], list(g["truth"]))
            pad[b, :k] = False
        yield torch.tensor(x, device=DEVICE), torch.tensor(y, device=DEVICE), torch.tensor(pad, device=DEVICE)

def listwise_loss(scores, y, pad):
    logp = torch.log_softmax(scores.masked_fill(pad, -1e9), dim=1)
    return -((logp * y).sum(1) / y.sum(1).clamp_min(1)).mean()

def fit_nn(build_model, fit_groups, cols, seed, valid_groups=None, budget=None, lr=1e-3, weight_decay=1e-2, max_epochs=60, patience=10):
    """valid_groups != None: dừng sớm theo NDCG@12 valid, trả (scorer tốt nhất, epoch tốt nhất); ngược lại train đúng `budget` epoch."""
    kept = [g for g in fit_groups if g["truth"] & set(g["items"].tolist())]
    rows = np.concatenate([g["x"][:, cols] for g in kept])
    mean, std = rows.mean(0), rows.std(0).clip(1e-6)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build_model(len(cols)).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    best, best_epoch, best_state, stale = -1.0, 0, None, 0
    for epoch in range(1, (budget or (3 if QUICK else max_epochs)) + 1):
        model.train()
        total = 0.0
        for x, y, pad in make_batches(kept, cols, mean, std, True, rng):
            optimizer.zero_grad(set_to_none=True)
            loss = listwise_loss(model(x, pad), y, pad)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += float(loss) * len(x)
        if valid_groups is None:
            continue
        score = evaluate(valid_groups, NNScorer(model, cols, mean, std))[1]["NDCG@12"]
        print(f"    epoch {epoch:>2} | train loss {total / len(kept):.4f} | valid NDCG@12 {score:.4f}", flush=True)
        if score > best:
            best, best_epoch, stale = score, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                break
    if valid_groups is not None:
        model.load_state_dict(best_state)
        return NNScorer(model, cols, mean, std), best_epoch
    return NNScorer(model, cols, mean, std), budget

def finalize_nn(name, build_model, result):
    """Model cuối để dùng/đem đi: huấn luyện trên selection+valid với 1,1 x epoch tốt nhất (trung vị các seed), kiểm tra trên test rồi lưu trọng số."""
    cols = [FEATURES_V2.index(n) for n in result["features"]]
    epochs = max(math.ceil(float(np.median([i["best"] for i in result["info"]])) * 1.1), 3)
    scorer, _ = fit_nn(build_model, train_groups + valid_groups, cols, SEED, budget=epochs)
    summary = evaluate(test_groups, scorer)[1]
    path = RESULTS_DIR / f"{name}.pt"
    torch.save({"state_dict": scorer.model.state_dict(), "architecture": name, "feature_columns": result["features"], "column_indices": cols,
                "mean": scorer.mean, "std": scorer.std, "epochs": epochs, "seed": SEED,
                "test": {k: summary[k] for k in ("HitRate@12", "NDCG@12", "HitRate@100")}}, path)
    print(f"đã lưu {path} ({path.stat().st_size / 1e3:.0f} KB) | {epochs} epoch | model cuối (1 seed) trên test: "
          f"Hit@12 {summary['HitRate@12']:.4f} NDCG@12 {summary['NDCG@12']:.4f} Hit@100 {summary['HitRate@100']:.4f}")
    return path

def load_nn_scorer(path, build_model):
    """Nạp lại model đã lưu thành scorer dùng được ngay (scorer.predict(X) với X = ma trận 24 đặc trưng của một khách)."""
    ck = torch.load(path, map_location=DEVICE, weights_only=False)
    model = build_model(len(ck["column_indices"])).to(DEVICE)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return NNScorer(model, ck["column_indices"], ck["mean"], ck["std"])
'''

NB03_EXPORT_CELL = r'''
# export-groups-cell: xuất nhóm ứng viên cho bộ notebook "reranker lab" (05..09). Chỉ chạy khi đặt HM_EXPORT_GROUPS=1.
if os.getenv("HM_EXPORT_GROUPS", "0") == "1":
    import pickle
    slim = lambda groups: [{"user": g["user"], "items": np.asarray(g["items"], dtype="int32"), "x": np.asarray(g["x"], dtype="float32"),
                            "truth": sorted(g["truth"])} for g in groups]
    groups_path = OUTPUT_DIR / "rerank_groups.pkl"
    groups_path.write_bytes(pickle.dumps({"selection": slim(train_groups), "valid": slim(valid_groups), "test": slim(test_groups),
                                          "features": FEATURES_V2, "seed": SEED}, protocol=4))
    print(f"đã xuất nhóm ứng viên -> {groups_path} ({groups_path.stat().st_size / 1e6:.0f} MB); chép vào HM_DATA_DIR để các notebook 05..09 dùng lại")
else:
    print("Bỏ qua xuất nhóm ứng viên (đặt HM_EXPORT_GROUPS=1 để xuất cho các notebook 05..09).")
'''

# --------------------------------------------------------------------------------------------------------------------
# Notebook theo từng mô hình
# --------------------------------------------------------------------------------------------------------------------
HOW_TO_RUN = """**Chạy**: nhóm ứng viên lấy từ `rerank_groups.pkl` (xem cell đầu; nếu chưa có, notebook tự dựng từ notebook 03, cần `HM_DATA_DIR` và `HM_RETRIEVAL_DIR`). Biến môi trường: `HM_LAB_QUICK=1` (chạy thử ~1 phút, số liệu không báo cáo), `HM_LAB_SEEDS` (mặc định 3), `HM_LAB_FEATURES` (`pruned17` mặc định | `full24` | danh sách cột). Kết quả lưu ở `docs/results/lab/<tên>.json`; notebook 09 gộp lại."""

NN_PROTOCOL_NOTE = """**Giao thức (giống notebook 03, để so ghép cặp được)**: huấn luyện trên nhóm `selection`, dừng sớm theo NDCG@12 của `valid` → số `valid`; sau đó huấn luyện lại trên `selection+valid` đúng 1,1× số epoch tốt nhất → số `test` (tower `refit`). Mỗi mô hình chạy 3 seed; chỉ số là trung bình, chênh lệch so với LightGBM là bootstrap ghép cặp theo khách (2.799 khách test). **Một cấu hình duy nhất cho mỗi kiến trúc, không tinh chỉnh siêu tham số**: nếu một kiến trúc thắng rõ thì mới đáng tinh chỉnh."""


def arch_notebook(title, intro, model_code, build_expr, name, extra_params=""):
    """Notebook kiến trúc nơ-ron: định nghĩa mô hình -> chạy giao thức -> so với LightGBM cùng đặc trưng và LightGBM 24."""
    run = f'''
result = run_model("{name}_" + FEATURE_SET, lambda *a, **kw: fit_nn({build_expr}, *a, **kw{extra_params}), cols_of(FEATURE_SET))
show([ref_same, result] + ([ref_full] if ref_full and ref_full["name"] != ref_same["name"] else []))
'''
    refs = '''
# mốc so sánh: LightGBM cùng bộ đặc trưng (bắt buộc) và LightGBM 24 đặc trưng (đang phục vụ). Tính một lần rồi dùng lại.
ref_same = ensure_lightgbm(FEATURE_SET)
ref_full = ensure_lightgbm("full24") if FEATURE_SET != "full24" else None
'''
    report = '''
v = verdict(result, ref_same)
if ref_full and ref_full["name"] != ref_same["name"]:
    compare(result, ref_full)
'''
    return [
        ("md", f"# {title}\n\n{intro}\n\n{NN_PROTOCOL_NOTE}\n\n{HOW_TO_RUN}"),
        ("code", SETUP), ("code", LOAD_GROUPS), ("code", PROTOCOL), ("code", LGBM), ("code", NN),
        ("md", "## Kiến trúc"), ("code", model_code),
        ("md", "## Huấn luyện và đánh giá\nCell đầu tính (hoặc nạp từ `docs/results/lab/`) hai mốc LightGBM: lần đầu mất vài phút và chỉ in một dòng sau mỗi seed (đừng ngắt); cell sau huấn luyện kiến trúc này trên GPU (3 seed, in từng epoch). Kết quả đã lưu được dùng lại ngay; đặt `HM_LAB_RERUN=1` để huấn luyện lại."),
        ("code", refs), ("code", run),
        ("md", "## So sánh ghép cặp với LightGBM\n`có ý nghĩa` = khoảng tin cậy 95% nằm hẳn một phía của 0. Tiêu chí \"cải thiện đáng kể\" (đặt trước): cận dưới CI95 của ΔNDCG@12 > 0, ΔHit@12 ≥ +0,005 trên test và cùng chiều dương trên valid. Nếu không đạt thì kiến trúc này không đáng bóc tách thêm."),
        ("code", report),
        ("md", "## Lưu model\nHuấn luyện model cuối (selection+valid, 1,1× epoch tốt nhất), lưu trọng số vào `docs/results/lab/<tên>.pt` (kèm cột đặc trưng, chuẩn hoá, số epoch), rồi nạp lại để kiểm chứng file lưu cho đúng điểm số cũ. Chưa nối vào hệ thống phục vụ."),
        ("code", f'''
ckpt = finalize_nn("{name}_" + FEATURE_SET, {build_expr}, result)
reloaded = load_nn_scorer(ckpt, {build_expr})
print("nạp lại từ file -> test:", {{k: round(v, 4) for k, v in evaluate(test_groups, reloaded)[1].items() if k in ("HitRate@12", "NDCG@12", "HitRate@100")}})
'''),
    ]


MLP_CODE = r'''
class MLPRanker(nn.Module):
    """Mỗi ứng viên được chấm ĐỘC LẬP bởi một MLP 3 lớp (không thấy các ứng viên khác của cùng khách)."""
    def __init__(self, n_features, hidden=128, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_features, hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden // 2, 1))
    def forward(self, x, pad_mask):          # x (B, N, F); pad_mask không dùng (mỗi token độc lập)
        return self.net(x).squeeze(-1)

build_mlp = lambda n_features: MLPRanker(n_features)
print(sum(p.numel() for p in build_mlp(len(cols_of(FEATURE_SET))).parameters()), "tham số")
'''

TRANSFORMER_CODE = r'''
D_MODEL, HEADS, LAYERS, FF, DROPOUT = 64, 4, 2, 128, 0.1

class SetTransformerRanker(nn.Module):
    """Mỗi ứng viên là một token; self-attention cho ứng viên "nhìn thấy" ~1.000 ứng viên còn lại của cùng khách (không mã hoá vị trí: danh sách là một tập).
    Điểm = đầu ra tuyến tính của token + một nhánh "wide" tuyến tính từ đặc trưng thô."""
    def __init__(self, n_features):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(n_features, D_MODEL), nn.GELU(), nn.Linear(D_MODEL, D_MODEL))
        layer = nn.TransformerEncoderLayer(D_MODEL, HEADS, FF, DROPOUT, activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, LAYERS, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(D_MODEL), nn.Linear(D_MODEL, 1))
        self.wide = nn.Linear(n_features, 1)
    def forward(self, x, pad_mask):          # pad_mask (B, N): True = đệm
        h = self.encoder(self.embed(x), src_key_padding_mask=pad_mask)
        return (self.head(h) + self.wide(x)).squeeze(-1)

build_set_transformer = lambda n_features: SetTransformerRanker(n_features)
print(sum(p.numel() for p in build_set_transformer(len(cols_of(FEATURE_SET))).parameters()), "tham số")
'''

DCN_CODE = r'''
class CrossLayer(nn.Module):
    """DCN-v2: x_{l+1} = x_0 * (W x_l + b) + x_l  (tương tác đặc trưng bậc cao, ma trận đầy đủ)."""
    def __init__(self, dim):
        super().__init__()
        self.linear = nn.Linear(dim, dim)
    def forward(self, x0, x):
        return x0 * self.linear(x) + x

class DCNv2Ranker(nn.Module):
    """Deep & Cross Network v2 (song song): nhánh cross 3 lớp + nhánh deep MLP, nối lại rồi chấm điểm. Mỗi ứng viên chấm độc lập."""
    def __init__(self, n_features, cross_layers=3, hidden=128, dropout=0.1):
        super().__init__()
        self.cross = nn.ModuleList([CrossLayer(n_features) for _ in range(cross_layers)])
        self.deep = nn.Sequential(nn.Linear(n_features, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, hidden // 2), nn.GELU())
        self.out = nn.Linear(n_features + hidden // 2, 1)
    def forward(self, x, pad_mask):
        c = x
        for layer in self.cross:
            c = layer(x, c)
        return self.out(torch.cat([c, self.deep(x)], dim=-1)).squeeze(-1)

build_dcn = lambda n_features: DCNv2Ranker(n_features)
print(sum(p.numel() for p in build_dcn(len(cols_of(FEATURE_SET))).parameters()), "tham số")
'''

PRUNED_NOTEBOOK = [
    ("md", """# 05 — Reranker LightGBM rút gọn đặc trưng (24 → 17)

**Câu hỏi**: bỏ các đặc trưng thừa có làm reranker kém đi không? Ablation theo nhóm (notebook 03 mục 6b, `docs/03_experiments_and_results.md` E14) cho thấy **7 cờ nguồn ứng viên** (`from_tower, from_recent, from_repeat, from_new, from_content, from_popular, from_cold`) bỏ đi mà ba chỉ số không đổi (Δ trong ±0,003, CI chứa 0). Notebook này kiểm tra lại độc lập và xuất model 17 đặc trưng.

**Vì sao đáng làm**: 17 đặc trưng còn lại đều giải thích được bằng lời — điểm của mô hình chính (2), độ phổ biến và tuổi món (4), nội dung (2), mua lại/mới (3), gu & giá (5: cùng loại, khoa, màu, loại gần nhất, giá), `launch_prior` (1) — thay vì 7 cờ nội bộ "món này do kênh nào chọn".

**Giao thức**: giống notebook 03 (fit `selection` + dừng sớm `valid` → số valid; refit `selection+valid` 1,1× vòng → số test), 3 seed LightGBM, bootstrap ghép cặp theo khách.

""" + HOW_TO_RUN),
    ("code", SETUP), ("code", LOAD_GROUPS), ("code", PROTOCOL), ("code", LGBM),
    ("md", "## 1. Huấn luyện 24 đặc trưng (đang phục vụ), 17 đặc trưng (đã bỏ 7 cờ nguồn) và 15 đặc trưng (rút gọn hơn)"),
    ("code", '''
full24 = ensure_lightgbm("full24")
pruned17 = ensure_lightgbm("pruned17")
compact15 = ensure_lightgbm("compact15")   # bỏ thêm seen_before, same_type_last, is_cold, các cờ còn lại: gọn hơn nhưng Hit@100 thấp hơn chút (E14)
show([full24, pruned17, compact15])
print("đặc trưng bị bỏ:", SOURCE_FLAGS)
'''),
    ("md", "## 2. So sánh ghép cặp\nMong đợi: mọi hàng `có ý nghĩa` biến mất (khoảng tin cậy chứa 0), nghĩa là 17 đặc trưng ngang 24."),
    ("code", '''
_ = compare(pruned17, full24, "pruned17")
_ = compare(compact15, full24, "compact15")
'''),
    ("md", "## 3. Đặc trưng nào còn lại quan trọng (gain của model 17 đặc trưng)\nTrain một model cuối trên `selection+valid` với 1,1× số vòng trung vị rồi in tỉ lệ gain theo từng đặc trưng."),
    ("code", '''
cols17 = cols_of("pruned17")
rounds = max(int(np.median([i["best"] for i in pruned17["info"]]) * 1.1), 10)
final, _ = fit_lgbm(train_groups + valid_groups, cols17, SEED, budget=rounds)
gain = final.booster.feature_importance("gain")
for name, g in sorted(zip(FEATURE_SETS["pruned17"], gain / gain.sum()), key=lambda x: -x[1]):
    print(f"{name:<16}{100 * g:6.1f}%  " + "#" * int(round(g * 100)))
'''),
    ("md", """## 4. Lưu model (24, 17 và 15 đặc trưng)
Với mỗi bộ đặc trưng: huấn luyện model cuối trên `selection+valid` (1,1× số vòng trung vị), ghi `reranker_lgbm_<bộ>.txt` + `model_meta_<bộ>.json` (thứ tự cột, số vòng, chỉ số test), rồi nạp lại file và so điểm với model trong bộ nhớ để chắc file lưu đúng. **Chưa thay đổi model đang phục vụ.** Muốn dùng bản 17 trong hệ thống phải: (1) chép file vào bundle `data/hm/serving`, (2) cho `HMRecommender` chọn cột theo `feature_columns` trong meta thay vì dùng cả 24 cột của `FEATURES_V2` (`apps/recommender/recsys/features.py`), (3) chạy lại `scripts/parity_check.py`, (4) đo lại E11 (chèn cold) và E13 (sampled)."""),
    ("code", '''
out = RESULTS_DIR
probe = test_groups[0]["x"]
for feature_set, res in (("full24", full24), ("pruned17", pruned17), ("compact15", compact15)):
    cols = cols_of(feature_set)
    n_rounds = max(int(np.median([i["best"] for i in res["info"]]) * 1.1), 10)
    model, _ = fit_lgbm(train_groups + valid_groups, cols, SEED, budget=n_rounds)
    path = out / f"reranker_lgbm_{feature_set}.txt"
    model.booster.save_model(str(path))
    (out / f"model_meta_{feature_set}.json").write_text(json.dumps({
        "ranker": "lightgbm_lambdarank", "feature_columns": FEATURE_SETS[feature_set], "column_indices_in_FEATURES_V2": cols,
        "dropped": [f for f in FEATURES_V2 if f not in FEATURE_SETS[feature_set]], "rounds": n_rounds, "seed": SEED,
        "test_hit12": res["test"]["HitRate@12"], "test_ndcg12": res["test"]["NDCG@12"], "test_hit100": res["test"]["HitRate@100"],
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    reloaded = lgb.Booster(model_file=str(path))
    same = np.allclose(reloaded.predict(probe[:, cols]), model.booster.predict(probe[:, cols]))
    print(f"{feature_set:<10} {n_rounds:>3} vòng | {path.name} ({path.stat().st_size / 1e3:.0f} KB) | nạp lại cho cùng điểm số: {same}")
'''),
]

COMPARISON_NOTEBOOK = [
    ("md", """# 09 — Tổng hợp: so sánh các kiến trúc reranker

Gộp kết quả của notebook 05–08 (mỗi notebook lưu `docs/results/lab/<tên>.json`). Mọi mô hình dùng **cùng nhóm ứng viên, cùng 24/17 đặc trưng, cùng giao thức và cùng seed**, nên so ghép cặp theo khách được. Chạy notebook này sau khi đã chạy các notebook kia (không cần GPU)."""),
    ("code", r'''
import json
import os
from pathlib import Path

import numpy as np

ROOT = next((p for p in [Path.cwd(), *Path.cwd().parents] if (p / "notebooks").is_dir()), None)
RESULTS_DIR = Path(os.getenv("HM_LAB_RESULTS") or (ROOT / "docs" / "results" / "lab" if ROOT else "/kaggle/working/hm_lab"))
results = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(RESULTS_DIR.glob("*.json")) if not p.stem.startswith("model_meta")}
INCLUDE_QUICK = os.getenv("HM_LAB_INCLUDE_QUICK", "0") == "1"   # chỉ để thử code; mặc định bỏ qua kết quả chạy quick
print("tìm thấy:", list(results))
'''),
    ("code", r'''
PER_USER_KEYS = ((12, "hit"), (12, "ndcg"), (100, "hit"))

def paired_ci(a, b, n_boot=2000, seed=0):
    users = sorted(set(a) & set(b))
    diff = np.asarray([a[u] - b[u] for u in users], dtype="float64")
    rng = np.random.default_rng(seed)
    boots = np.asarray([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(n_boot)])
    return float(diff.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
'''),
    ("md", "## Bảng chính (test, trung bình 3 seed) và chênh lệch so với LightGBM 24 đặc trưng đang phục vụ"),
    ("code", r'''
ref_name = os.getenv("HM_LAB_REFERENCE", "lightgbm_full24")
ref = results[ref_name]
fmt = lambda x: f"{x:.4f}".replace(".", ",")
sfmt = lambda t: f"{t[0]:+.4f} [{t[1]:+.4f}; {t[2]:+.4f}]".replace(".", ",")
lines = ["| Mô hình | # đặc trưng | Hit@12 valid | Hit@12 test | NDCG@12 test | Hit@100 test | Δ Hit@12 test vs " + ref_name + " | Δ NDCG@12 test | Δ Hit@100 test |", "|---|--:|--:|--:|--:|--:|---|---|---|"]
for name, r in results.items():
    if r.get("quick") and not INCLUDE_QUICK:
        continue
    if name == ref_name:
        d = ["–", "–", "–"]
    else:
        d = [sfmt(paired_ci(r["per_user"][f"test_{m}@{k}"], ref["per_user"][f"test_{m}@{k}"])) for k, m in ((12, "hit"), (12, "ndcg"), (100, "hit"))]
    lines.append(f"| `{name}` | {r['n_features']} | {fmt(r['valid']['HitRate@12'])} | {fmt(r['test']['HitRate@12'])} | {fmt(r['test']['NDCG@12'])} | {fmt(r['test']['HitRate@100'])} | {d[0]} | {d[1]} | {d[2]} |")
print("\n".join(lines))
'''),
    ("md", "## Biểu đồ (nếu có matplotlib)"),
    ("code", r'''
try:
    import matplotlib.pyplot as plt
    names = [n for n, r in results.items() if INCLUDE_QUICK or not r.get("quick")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (key, title) in zip(axes, (("HitRate@12", "Hit@12 (test)"), ("NDCG@12", "NDCG@12 (test)"), ("HitRate@100", "Hit@100 (test)"))):
        vals = [results[n]["test"][key] for n in names]
        ax.barh(names, vals); ax.set_title(title); ax.invert_yaxis()
        ax.set_xlim(min(vals) * 0.9, max(vals) * 1.05)
    plt.tight_layout(); plt.show()
except ImportError:
    print("không có matplotlib - bỏ qua biểu đồ")
'''),
    ("md", "**Cách đọc**: khoảng tin cậy chứa 0 nghĩa là chưa thấy khác biệt thật. Một kiến trúc chỉ đáng nghiên cứu sâu khi cận dưới của ΔNDCG@12 > 0 và ΔHit@12 ≥ +0,005 (tiêu chí đặt trước trong các notebook 06–08). Dán bảng markdown ở trên vào `docs/03_experiments_and_results.md` (mục E15) cùng ngày chạy."),
]


def metric_functions() -> str:
    cells = json.loads(NB03.read_text(encoding="utf-8"))["cells"]
    src = next("".join(c["source"]) for c in cells if c["cell_type"] == "code" and "def per_user_metrics" in "".join(c["source"]))
    lines = src.splitlines()
    wanted = ("rank_groups", "per_user_metrics", "summarize")
    parts = {n.name: "\n".join(lines[n.lineno - 1:n.end_lineno]) for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name in wanted}
    assert set(parts) == set(wanted), parts.keys()
    return "\n\n".join(parts[n] for n in wanted)


def to_notebook(slug: str, cells: list[tuple[str, str]], functions: str) -> dict:
    out = []
    for i, (kind, text) in enumerate(cells):
        text = text.strip("\n").replace("@@METRIC_FUNCTIONS@@", functions)
        cell = {"cell_type": "markdown" if kind == "md" else "code", "id": f"{slug[:2]}-{i:02d}", "metadata": {}, "source": text.splitlines(keepends=True)}
        if kind == "code":
            cell.update({"execution_count": None, "outputs": []})
        out.append(cell)
    return {"cells": out, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


def keep_outputs(notebook: dict, path: Path) -> int:
    """Sinh lại notebook không làm mất output đã chạy: cell có cùng id và cùng mã nguồn giữ nguyên output + execution_count."""
    if not path.is_file():
        return 0
    old = {c["id"]: c for c in json.loads(path.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"}
    kept = 0
    for cell in notebook["cells"]:
        before = old.get(cell["id"])
        if cell["cell_type"] == "code" and before and before["source"] == cell["source"] and before.get("outputs"):
            cell["outputs"], cell["execution_count"] = before["outputs"], before.get("execution_count")
            kept += 1
    return kept


def patch_notebook_03() -> None:
    """Thêm (một lần) cell xuất nhóm ứng viên vào notebook 03, SAU cell ablation để không dịch chỉ số cell mà các script đang dùng."""
    nb = json.loads(NB03.read_text(encoding="utf-8"))
    if any("# export-groups-cell" in "".join(c["source"]) for c in nb["cells"]):
        return
    at = next(i for i, c in enumerate(nb["cells"]) if "# ablation-cell" in "".join(c["source"])) + 1
    nb["cells"][at:at] = [{"cell_type": "code", "id": "export-groups-code", "metadata": {}, "execution_count": None, "outputs": [],
                           "source": NB03_EXPORT_CELL.strip("\n").splitlines(keepends=True)}]
    NB03.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("patched notebook 03: export-groups cell at", at)


def main() -> None:
    patch_notebook_03()
    functions = metric_functions()
    books = {
        "05_hm_reranker_lightgbm_pruned": PRUNED_NOTEBOOK,
        "06_hm_reranker_mlp_listwise": arch_notebook(
            "06 — Reranker MLP (loss listwise)",
            "**Họ mô hình khác LightGBM**: mạng nơ-ron truyền thẳng chấm điểm từng ứng viên độc lập, huấn luyện bằng loss softmax trên cả danh sách của khách (listwise) thay vì cây quyết định. Đây là đối chứng \"đơn giản nhất\" của họ nơ-ron: nếu MLP không bằng LightGBM thì phức tạp hơn nữa mới có cơ hội.",
            MLP_CODE, "build_mlp", "mlp_listwise"),
        "07_hm_reranker_set_transformer": arch_notebook(
            "07 — Reranker Set-Transformer (attention giữa các ứng viên)",
            "**Khác LightGBM về bản chất**: LightGBM và MLP chấm từng ứng viên riêng lẻ; ở đây mỗi ứng viên \"nhìn thấy\" toàn bộ ~1.000 ứng viên của cùng khách qua self-attention (ví dụ biết món này nổi hơn hay kém hơn so với phần còn lại của danh sách), rồi mới chấm điểm. Loss listwise. Chạy trên GPU (RTX 3050 4 GB: 8 khách × 1.000 token mỗi bước; giảm `HM_LAB_BATCH_GROUPS` nếu hết VRAM).",
            TRANSFORMER_CODE, "build_set_transformer", "set_transformer"),
        "08_hm_reranker_dcn_v2": arch_notebook(
            "08 — Reranker DCN-v2 (tương tác đặc trưng tường minh)",
            "**Họ mô hình xếp hạng chuẩn của hệ gợi ý công nghiệp**: Deep & Cross Network v2 học tương tác đặc trưng bậc cao qua các lớp cross (nhân từng phần tử) song song với MLP. Chấm điểm từng ứng viên độc lập, loss listwise. Trả lời câu hỏi \"LightGBM thắng vì cây tự tạo tương tác, hay mạng nơ-ron có cấu trúc tương tác cũng làm được?\"",
            DCN_CODE, "build_dcn", "dcn_v2"),
        "09_hm_reranker_comparison": COMPARISON_NOTEBOOK,
    }
    for slug, cells in books.items():
        path = NOTEBOOKS / f"{slug}.ipynb"
        notebook = to_notebook(slug, cells, functions)
        kept = keep_outputs(notebook, path)
        path.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print("wrote", slug, f"(giữ output của {kept} cell không đổi)" if kept else "")


if __name__ == "__main__":
    main()
