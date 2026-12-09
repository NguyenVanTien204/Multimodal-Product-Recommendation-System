"""Sinh notebook 10 - nghiên cứu bóc tách MLP listwise (kế thừa khung chung của bộ notebook 05..09).

Chạy:  python scripts/build_hm_rerank_study_notebook.py     (chỉ ghi 10_hm_mlp_study.ipynb; giữ output đã chạy của cell không đổi)

Mọi tiêu chí quyết định được viết TRƯỚC khi chạy (cell markdown đầu notebook + hàm `decide()`), siêu tham số chỉ được xét trên
`valid`, `test` chỉ dùng để báo cáo.
"""
from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("lab_builder", HERE / "build_hm_rerank_lab_notebooks.py")
lab = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lab)

INTRO = """# 10 — Bóc tách MLP listwise (nghiên cứu để quyết định có thay reranker của luận văn hay không)

Các notebook 06–08 cho thấy mạng nơ-ron huấn luyện bằng loss listwise (softmax trên cả danh sách ứng viên của một khách) hơn LightGBM LambdaRank ở top-12, và **MLP 10,6 nghìn tham số ngang Set-Transformer 72 nghìn tham số** nên attention không phải nguyên nhân. Notebook này kiểm tra xem MLP listwise có đủ vững để thay LightGBM trong luận văn không.

**Mọi tiêu chí đặt trước khi chạy** (đừng sửa sau khi xem kết quả; siêu tham số chỉ chọn/xét trên `valid`, `test` chỉ báo cáo):

| # | Câu hỏi | Phép đo | Đạt khi |
|---|---|---|---|
| S1 | Công thuộc về *loss* hay *mạng nơ-ron*? | LightGBM với 3 loss (LambdaRank / softmax XE-NDCG / nhị phân) × MLP với 2 loss (listwise / pointwise BCE) | Mô tả, không đạt/trượt: đọc 3 đối chiếu (loss trong MLP, loss trong cây, họ mô hình ở cùng loss) |
| R1 | Hơn LightGBM, không do may mắn seed? | 8 seed, MLP − LightGBM, 17 đặc trưng | Cận dưới CI95 của ΔNDCG@12 test > 0 **và** ΔHit@12 test ≥ +0,005 **và** ΔHit@12 valid > 0 |
| R2 | Không phụ thuộc bộ đặc trưng? | 4 bộ (24 / 17 / 15 / 9), MLP − LightGBM cùng bộ | ΔNDCG@12 test > 0 ở cả 4 bộ **và** CI95 > 0 ở ≥ 2 bộ |
| R3 | Không do chọn siêu tham số may mắn? | Đổi từng siêu tham số một (11 cấu hình × 2 seed), đo NDCG@12 **valid** | ≥ 80% cấu hình có NDCG@12 valid ≥ LightGBM 17 |
| R4 | Không tệ ở nhóm quan trọng? | Lát warm / strict-cold / never-sold / mua lại / khám phá, ΔHit@12 test | Mọi lát: cận dưới CI95 > −0,005 (không kém hơn đáng kể) |
| R5 | Chính sách chèn cold (E11) vẫn dùng được? | Chèn mỗi 10 vị trí, MLP | Hit@100 nhóm never-sold ≥ 0,02 **và** Hit@100 tổng không thấp hơn LightGBM + cùng chính sách quá 0,01 |
| R6 | Giải thích được? | Permutation importance (MLP và LightGBM) | Mô tả: so hai mô hình dựa vào những đặc trưng nào |
| R7 | Chạy được khi phục vụ? | Thời gian chấm điểm 1 khách (~1.000 ứng viên), 1 luồng CPU | Trung vị < 50 ms |

**Kết luận chung**: "đẹp" = R1, R2, R3, R4, R5 và R7 cùng đạt. Hàm `decide()` ở cuối notebook in bảng đạt/trượt.

""" + lab.HOW_TO_RUN + """ Riêng notebook này: `HM_STUDY_SEEDS` (8), `HM_STUDY_S4_SEEDS` (2). Mỗi mục lưu kết quả ở `docs/results/lab/study_*.json` và dùng lại lần sau (`HM_LAB_RERUN=1` để chạy lại). Các mục S5–S7 cần `rerank_meta.pkl` (lịch sử khách, danh sách kênh cold, độ phủ item) — tự dựng từ notebook 03 nếu chưa có."""

EXTENSIONS = r'''
# ---- mở rộng riêng cho notebook này (không đổi các cell chung của 05..09) ----
import copy

EVAL_BATCH = int(os.getenv("HM_LAB_EVAL_BATCH", "16"))     # số khách mỗi lô khi chấm điểm
STUDY_SEEDS = 2 if QUICK else int(os.getenv("HM_STUDY_SEEDS", "8"))
S4_SEEDS = 1 if QUICK else int(os.getenv("HM_STUDY_S4_SEEDS", "2"))
FEATURE_SETS["minimal9"] = ["tower_z", "log_pop_recent", "recent_share", "content_anchor", "from_repeat", "repeat_count", "dept_aff", "log_price_ratio", "age_days"]
COLS17 = cols_of("pruned17")

class _Replay:
    """Giao diện predict(X) trả lần lượt điểm đã tính theo lô, đúng thứ tự nhóm (rank_groups duyệt tuần tự)."""
    def __init__(self, scores):
        self._it = iter(scores)
    def predict(self, X):
        return next(self._it)

@torch.no_grad()
def _predict_groups(self, groups, batch=None):
    self.model.eval()
    batch, out = batch or EVAL_BATCH, []
    for start in range(0, len(groups), batch):
        chunk = groups[start:start + batch]
        n = max(len(g["items"]) for g in chunk)
        x = np.zeros((len(chunk), n, len(self.cols)), dtype="float32")
        pad = np.ones((len(chunk), n), dtype=bool)
        for b, g in enumerate(chunk):
            k = len(g["items"])
            x[b, :k] = (g["x"][:, self.cols] - self.mean) / self.std
            pad[b, :k] = False
        scores = self.model(torch.tensor(x, device=DEVICE), torch.tensor(pad, device=DEVICE)).cpu().numpy()
        out.extend(scores[b, :len(g["items"])] for b, g in enumerate(chunk))
    return out
NNScorer.predict_groups = _predict_groups

def as_ranker(groups, scorer):
    return _Replay(scorer.predict_groups(groups)) if hasattr(scorer, "predict_groups") else scorer

def evaluate(groups, scorer):          # ghi đè bản trong cell giao thức: chấm điểm theo lô (cùng kết quả, nhanh hơn nhiều)
    targets = {g["user"]: g["truth"] for g in groups}
    per_user = per_user_metrics(rank_groups(groups, as_ranker(groups, scorer)), targets)
    return per_user, summarize(per_user)

class MLPConfigurable(nn.Module):
    """Giống MLPRanker của notebook 06 khi (hidden, depth, dropout) = (128, 2, 0.1)."""
    def __init__(self, n_features, hidden=128, depth=2, dropout=0.1):
        super().__init__()
        layers, prev = [], n_features
        for i in range(depth):
            width = max(hidden // (2 ** i), 8)
            layers += [nn.Linear(prev, width), nn.GELU(), nn.Dropout(dropout)]
            prev = width
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)
    def forward(self, x, pad_mask):
        return self.net(x).squeeze(-1)

build_mlp = lambda n_features: MLPConfigurable(n_features)

def pointwise_loss(scores, y, pad, pos_weight):
    bce = nn.functional.binary_cross_entropy_with_logits(scores, y, reduction="none", pos_weight=torch.tensor(pos_weight, device=DEVICE))
    keep = ~pad
    return (bce * keep).sum() / keep.sum()

def fit_nn2(build_model, fit_groups, cols, seed, valid_groups=None, budget=None, lr=1e-3, weight_decay=1e-2, max_epochs=60, patience=10, loss="listwise", verbose=True):
    """Như fit_nn (notebook 06-08) nhưng: chuẩn bị tensor một lần, chấm valid theo lô, chọn được loss ('listwise' | 'pointwise')."""
    kept = [g for g in fit_groups if g["truth"] & set(g["items"].tolist())]
    rows = np.concatenate([g["x"][:, cols] for g in kept])
    mean, std = rows.mean(0), rows.std(0).clip(1e-6)
    prepared = [(((g["x"][:, cols] - mean) / std).astype("float32"), np.isin(g["items"], list(g["truth"])).astype("float32")) for g in kept]
    n_pos = float(sum(y.sum() for _, y in prepared)); n_all = float(sum(len(y) for _, y in prepared))
    pos_weight = math.sqrt((n_all - n_pos) / max(n_pos, 1.0))    # chỉ dùng cho loss pointwise
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build_model(len(cols)).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    best, best_epoch, best_state, stale = -1.0, 0, None, 0
    for epoch in range(1, (budget or (3 if QUICK else max_epochs)) + 1):
        model.train()
        total, order = 0.0, rng.permutation(len(prepared))
        for start in range(0, len(order), NN_BATCH_GROUPS):
            chunk = [prepared[i] for i in order[start:start + NN_BATCH_GROUPS]]
            n = max(len(y) for _, y in chunk)
            x = np.zeros((len(chunk), n, len(cols)), dtype="float32"); y = np.zeros((len(chunk), n), dtype="float32"); pad = np.ones((len(chunk), n), dtype=bool)
            for b, (xb, yb) in enumerate(chunk):
                x[b, :len(yb)], y[b, :len(yb)], pad[b, :len(yb)] = xb, yb, False
            x, y, pad = torch.tensor(x, device=DEVICE), torch.tensor(y, device=DEVICE), torch.tensor(pad, device=DEVICE)
            optimizer.zero_grad(set_to_none=True)
            scores = model(x, pad)
            value = listwise_loss(scores, y, pad) if loss == "listwise" else pointwise_loss(scores, y, pad, pos_weight)
            value.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += float(value) * len(chunk)
        if valid_groups is None:
            continue
        score = evaluate(valid_groups, NNScorer(model, cols, mean, std))[1]["NDCG@12"]
        if verbose:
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

def fit_lgbm_obj(objective):
    """LightGBM với loss khác (rank_xendcg = softmax listwise gần NDCG; binary = pointwise có trọng số dương sqrt(neg/pos))."""
    def fit(fit_groups, cols, seed, valid_groups=None, budget=None):
        X, y, sizes = stack_groups(fit_groups, cols)
        params = {**LGB_PARAMS, "seed": seed, "objective": objective}
        if objective == "binary":
            params["scale_pos_weight"] = math.sqrt((len(y) - y.sum()) / max(y.sum(), 1.0))
        train_set = lgb.Dataset(X, label=y, group=sizes)
        if valid_groups is not None:
            Xv, yv, sv = stack_groups(valid_groups, cols)
            booster = lgb.train(params, train_set, num_boost_round=60 if QUICK else 1500, valid_sets=[lgb.Dataset(Xv, label=yv, group=sv)],
                                callbacks=[lgb.early_stopping(60, verbose=False)])
            return LGBMScorer(booster, cols), (booster.best_iteration or booster.current_iteration())
        return LGBMScorer(lgb.train(params, train_set, num_boost_round=budget), cols), budget
    return fit

fit_mlp_listwise = lambda *a, **k: fit_nn2(build_mlp, *a, **k)

def cached(name, fn):
    """Kết quả của một mục nghiên cứu: lưu docs/results/lab/study_<name>.json, dùng lại lần sau."""
    path = RESULTS_DIR / f"study_{name}.json"
    if path.is_file() and not RERUN:
        print(f"[{name}] nạp kết quả đã lưu ({path.name}); HM_LAB_RERUN=1 để chạy lại")
        return json.loads(path.read_text(encoding="utf-8"))
    out = fn()
    path.write_text(json.dumps(out, ensure_ascii=False, default=float), encoding="utf-8")
    return out

def contrast_row(a, b):
    return {key: paired_ci(a["per_user"][key], b["per_user"][key]) for key in a["per_user"]}
'''

S1 = r'''
# S1 - tách nguyên nhân: cùng 17 đặc trưng, cùng giao thức; thay LOSS trong cây và trong MLP
def s1():
    runs = {
        "lgbm_lambdarank": ensure_lightgbm("pruned17"),
        "lgbm_xendcg": run_model("lgbm_xendcg_pruned17", fit_lgbm_obj("rank_xendcg"), COLS17),
        "lgbm_binary": run_model("lgbm_binary_pruned17", fit_lgbm_obj("binary"), COLS17),
        "mlp_listwise": load_result("mlp_listwise_pruned17") or run_model("mlp_listwise_pruned17", fit_mlp_listwise, COLS17),
        "mlp_pointwise": run_model("mlp_pointwise_pruned17", lambda *a, **k: fit_nn2(build_mlp, *a, loss="pointwise", **k), COLS17),
    }
    show(list(runs.values()))
    pairs = {"loss trong MLP: listwise - pointwise": ("mlp_listwise", "mlp_pointwise"),
             "loss trong cây: xendcg - lambdarank": ("lgbm_xendcg", "lgbm_lambdarank"),
             "loss trong cây: lambdarank - binary": ("lgbm_lambdarank", "lgbm_binary"),
             "họ mô hình cùng loss softmax: MLP - cây": ("mlp_listwise", "lgbm_xendcg"),
             "họ mô hình cùng loss pointwise: MLP - cây": ("mlp_pointwise", "lgbm_binary")}
    out = {"summary": {k: {"valid": v["valid"], "test": v["test"]} for k, v in runs.items()}, "contrasts": {}}
    for label, (a, b) in pairs.items():
        out["contrasts"][label] = compare(runs[a], runs[b], label)
    return out

S1_RESULT = cached("s1_loss_isolation", s1)
'''

S2 = r'''
# S2 - độ ổn định: nhiều seed hơn cho hai mô hình chính
def s2():
    mlp = run_model(f"mlp_listwise_pruned17_s{STUDY_SEEDS}", fit_mlp_listwise, COLS17, seeds=STUDY_SEEDS)
    gbm = run_model(f"lightgbm_pruned17_s{STUDY_SEEDS}", fit_lgbm, COLS17, seeds=STUDY_SEEDS)
    show([gbm, mlp])
    return {"verdict": verdict(mlp, gbm), "contrast": compare(mlp, gbm, "MLP - LightGBM (nhiều seed)"),
            "mlp": {"valid": mlp["valid"], "test": mlp["test"], "info": mlp["info"]}, "lgbm": {"valid": gbm["valid"], "test": gbm["test"], "info": gbm["info"]}}

S2_RESULT = cached("s2_seeds", s2)
'''

S3 = r'''
# S3 - có phụ thuộc bộ đặc trưng không? MLP và LightGBM trên cùng bộ, 4 bộ
def s3():
    out = {}
    for fs in ("full24", "pruned17", "compact15", "minimal9"):
        gbm = ensure_lightgbm(fs)
        mlp = load_result(f"mlp_listwise_{fs}") or run_model(f"mlp_listwise_{fs}", fit_mlp_listwise, cols_of(fs))
        show([gbm, mlp])
        out[fs] = {"n_features": len(cols_of(fs)), "lgbm": {"valid": gbm["valid"], "test": gbm["test"]}, "mlp": {"valid": mlp["valid"], "test": mlp["test"]},
                   "contrast": compare(mlp, gbm, f"MLP - LightGBM ({fs})")}
    return out

S3_RESULT = cached("s3_feature_sets", s3)
'''

S4 = r'''
# S4 - độ nhạy siêu tham số: đổi từng tham số một quanh cấu hình gốc; chỉ đo trên VALID (không dùng test để chọn)
BASE_CFG = dict(hidden=128, depth=2, dropout=0.1, lr=1e-3, weight_decay=1e-2)
VARIANTS = {"base": {}, "hidden64": {"hidden": 64}, "hidden256": {"hidden": 256}, "depth1": {"depth": 1}, "depth3": {"depth": 3},
            "dropout0": {"dropout": 0.0}, "dropout0.3": {"dropout": 0.3}, "lr3e-4": {"lr": 3e-4}, "lr3e-3": {"lr": 3e-3},
            "wd1e-3": {"weight_decay": 1e-3}, "wd1e-1": {"weight_decay": 1e-1}}

def s4():
    reference = ensure_lightgbm("pruned17")["valid"]
    out = {"lightgbm17_valid": {k: reference[k] for k in ("HitRate@12", "NDCG@12", "HitRate@100")}, "variants": {}}
    for name, delta in VARIANTS.items():
        cfg, summaries, epochs = {**BASE_CFG, **delta}, [], []
        for s in range(S4_SEEDS):
            scorer, best = fit_nn2(lambda n_features, c=cfg: MLPConfigurable(n_features, c["hidden"], c["depth"], c["dropout"]), train_groups, COLS17, SEED + s,
                                   valid_groups=valid_groups, lr=cfg["lr"], weight_decay=cfg["weight_decay"], verbose=False)
            summaries.append(evaluate(valid_groups, scorer)[1]); epochs.append(best)
        out["variants"][name] = {"config": cfg, "best_epochs": epochs, **{k: float(np.mean([m[k] for m in summaries])) for k in ("HitRate@12", "NDCG@12", "HitRate@100")}}
        v = out["variants"][name]
        print(f"{name:<11} valid Hit@12 {v['HitRate@12']:.4f}  NDCG@12 {v['NDCG@12']:.4f}  Hit@100 {v['HitRate@100']:.4f}  epoch {epochs}", flush=True)
    better = [n for n, v in out["variants"].items() if v["NDCG@12"] >= reference["NDCG@12"]]
    out["share_ge_lightgbm"] = len(better) / len(out["variants"])
    print(f"\nLightGBM 17 valid NDCG@12 = {reference['NDCG@12']:.4f}; {len(better)}/{len(out['variants'])} cấu hình MLP >= mốc này")
    return out

S4_RESULT = cached("s4_hyperparameters", s4)
'''

META = r'''
# Dữ liệu phụ cho S5-S7 (chỉ cửa sổ test): lịch sử khách (mua lại/khám phá), độ phủ item, danh sách kênh cold
META_CANDIDATES = [Path(p) for p in (os.getenv("HM_META_CACHE"), DATA_DIR / "rerank_meta.pkl", "/kaggle/working/rerank_meta.pkl", "rerank_meta.pkl") if p]

def build_meta_from_notebook_03():
    paths = [Path("03_hm_reranking_evaluation.ipynb")] + ([ROOT / "notebooks" / "03_hm_reranking_evaluation.ipynb"] if ROOT else [])
    nb03 = next((p for p in paths if p.is_file()), None)
    assert nb03 is not None and os.getenv("HM_RETRIEVAL_DIR"), "cần notebook 03 và HM_RETRIEVAL_DIR để dựng rerank_meta.pkl"
    os.environ.setdefault("HM_DATA_DIR", str(DATA_DIR))
    os.environ.setdefault("HM_RERANK_DIR", str(RESULTS_DIR / "_nb03_tmp"))
    cells = json.loads(nb03.read_text(encoding="utf-8"))["cells"]
    ns = {"__name__": "__build_meta__"}
    for i, cell in enumerate(cells[:17]):
        if cell["cell_type"] == "code" and i != 12:
            exec(compile("".join(cell["source"]), f"<nb03 cell {i}>", "exec"), ns)
    train, selection, valid, test = ns["train"], ns["selection"], ns["valid"], ns["test"]
    context = {u: train.get(u, []) + selection.get(u, []) + valid.get(u, []) for u in test}
    groups, _ = ns["build_window"]("test", context, test, ns["towers"]["refit"])
    return {"degree": np.asarray(ns["towers"]["refit"]["degree"]), "seen": np.asarray(ns["STATS"]["test"]["seen"]),
            "context": {u: sorted(set(v)) for u, v in context.items()}, "cold_list": {g["user"]: [int(i) for i in g["cold_list"]] for g in groups}}

meta_file = next((p for p in META_CANDIDATES if p.is_file()), None)
if meta_file is None:
    t0 = time.time()
    META = build_meta_from_notebook_03()
    meta_file = META_CANDIDATES[0] if META_CANDIDATES else Path("rerank_meta.pkl")
    try:
        meta_file.write_bytes(pickle.dumps(META, protocol=4))
    except OSError:
        meta_file = Path("rerank_meta.pkl"); meta_file.write_bytes(pickle.dumps(META, protocol=4))
    print(f"đã dựng rerank_meta.pkl trong {time.time() - t0:.0f}s -> {meta_file}")
else:
    META = pickle.loads(meta_file.read_bytes())
    print("nạp rerank_meta.pkl từ", meta_file)

CONTEXT_SETS = {u: set(v) for u, v in META["context"].items()}
DEGREE, SEEN = META["degree"], META["seen"]
SLICES = {"overall": None,
          "warm_items": lambda u, i: DEGREE[i] > 0,
          "strict_cold_items": lambda u, i: DEGREE[i] == 0,
          "never_sold_items": lambda u, i: SEEN[i] == 0,
          "repeat_items": lambda u, i: i in CONTEXT_SETS.get(u, ()),
          "explore_items": lambda u, i: i not in CONTEXT_SETS.get(u, ())}
TARGETS = {g["user"]: g["truth"] for g in test_groups}
'''

FINALS = r'''
# Model cuối (3 seed mỗi họ) huấn luyện trên selection+valid với số vòng/epoch từ S2 - dùng cho S5, S6, S7, S8
FINAL_SEEDS = 1 if QUICK else 3
def make_finals():
    s2 = S2_RESULT
    epochs = max(math.ceil(float(np.median([i["best"] for i in s2["mlp"]["info"]])) * 1.1), 3)
    rounds = max(math.ceil(float(np.median([i["best"] for i in s2["lgbm"]["info"]])) * 1.1), 10)
    mlp = [fit_nn2(build_mlp, train_groups + valid_groups, COLS17, SEED + s, budget=epochs)[0] for s in range(FINAL_SEEDS)]
    gbm = [fit_lgbm(train_groups + valid_groups, COLS17, SEED + s, budget=rounds)[0] for s in range(FINAL_SEEDS)]
    print(f"model cuối: MLP {epochs} epoch x {FINAL_SEEDS} seed, LightGBM {rounds} vòng x {FINAL_SEEDS} seed")
    return {"mlp": mlp, "lgbm": gbm}

FINALS = make_finals()
RANKINGS = {fam: [rank_groups(test_groups, as_ranker(test_groups, sc)) for sc in scs] for fam, scs in FINALS.items()}

def per_user_mean(rankings, flt, key_k, key_metric, targets=TARGETS):
    """Trung bình theo seed của chỉ số từng khách (cùng tập khách cho mọi mô hình)."""
    per = [per_user_metrics(r, targets, target_filter=flt) for r in rankings]
    return {u: float(np.mean([p[key_k][key_metric][u] for p in per])) for u in per[0][key_k][key_metric]}
'''

S5 = r'''
# S5 - theo lát: MLP có tệ hơn LightGBM ở nhóm nào không (warm / cold / never-sold / mua lại / khám phá)?
def s5():
    out = {}
    print(f"{'lát':<20}{'#khách':>7}  {'Hit@12 LGBM':>11}{'Hit@12 MLP':>11}   Δ Hit@12 [CI95]              Δ NDCG@12 [CI95]             Δ Hit@100 [CI95]")
    for name, flt in SLICES.items():
        row = {}
        for k, metric in ((12, "hit"), (12, "ndcg"), (100, "hit")):
            a = per_user_mean(RANKINGS["mlp"], flt, k, metric)
            b = per_user_mean(RANKINGS["lgbm"], flt, k, metric)
            row[f"{metric}@{k}"] = {"mlp": float(np.mean(list(a.values()))), "lgbm": float(np.mean(list(b.values()))), "users": len(a), **paired_ci(a, b)}
        out[name] = row
        f = lambda d: f"{d['mean']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]"
        print(f"{name:<20}{row['hit@12']['users']:>7}  {row['hit@12']['lgbm']:>11.4f}{row['hit@12']['mlp']:>11.4f}   {f(row['hit@12'])}  {f(row['ndcg@12'])}  {f(row['hit@100'])}")
    return out

S5_RESULT = cached("s5_slices", s5)
'''

S6 = r'''
# S6 - chèn vị trí cold (E11): cứ N vị trí dành 1 chỗ cho item của kênh cold; MLP có hưởng lợi như LightGBM không?
def s6():
    never = SLICES["never_sold_items"]
    out = {}
    for fam in ("lgbm", "mlp"):
        for every in (0, 10, 5):
            rankings = RANKINGS[fam] if every == 0 else [{g["user"]: interleave_cold(r[g["user"]], META["cold_list"].get(g["user"], []), every) for g in test_groups} for r in RANKINGS[fam]]
            row = {}
            for label, flt, k, metric in (("hit12", None, 12, "hit"), ("hit100", None, 100, "hit"), ("never_sold_hit100", never, 100, "hit")):
                values = per_user_mean(rankings, flt, k, metric)
                row[label] = float(np.mean(list(values.values())))
                row[label + "_per_user"] = values
            out[f"{fam}/every{every}"] = row
    print(f"{'mô hình / chèn':<18}{'Hit@12':>9}{'Hit@100':>9}{'Hit@100 never-sold':>20}")
    for key, row in out.items():
        print(f"{key:<18}{row['hit12']:>9.4f}{row['hit100']:>9.4f}{row['never_sold_hit100']:>20.4f}")
    for every in (10, 5):
        out[f"delta_overall_hit100/every{every}"] = paired_ci(out[f"mlp/every{every}"]["hit100_per_user"], out[f"lgbm/every{every}"]["hit100_per_user"])
        print(f"MLP - LightGBM, chèn mỗi {every}: Hit@100 tổng", out[f"delta_overall_hit100/every{every}"])
    for row in out.values():
        if isinstance(row, dict):
            row.pop("hit12_per_user", None); row.pop("hit100_per_user", None); row.pop("never_sold_hit100_per_user", None)
    return out

S6_RESULT = cached("s6_cold_slots", s6)
'''

S7 = r'''
# S7 - giải thích: permutation importance. Xáo trộn một đặc trưng GIỮA các ứng viên của cùng một khách (giữ nguyên phân phối) và đo NDCG@12 test giảm bao nhiêu
def permuted_groups(groups, column, rng):
    out = []
    for g in groups:
        x = g["x"].copy()
        x[:, column] = x[rng.permutation(len(x)), column]
        out.append({**g, "x": x})
    return out

def s7(repeats=3):
    base = {fam: evaluate(test_groups, scs[0])[1]["NDCG@12"] for fam, scs in FINALS.items()}
    out = {"baseline_ndcg12": base, "features": {}}
    rng = np.random.default_rng(0)
    for name in FEATURE_SETS["pruned17"]:
        column = FEATURES_V2.index(name)
        row = {}
        for fam, scs in FINALS.items():
            drops = [base[fam] - evaluate(permuted_groups(test_groups, column, rng), scs[0])[1]["NDCG@12"] for _ in range(1 if QUICK else repeats)]
            row[fam] = float(np.mean(drops))
        out["features"][name] = row
    print(f"NDCG@12 test gốc: MLP {base['mlp']:.4f} | LightGBM {base['lgbm']:.4f}\n{'đặc trưng':<16}{'MLP giảm':>10}{'LightGBM giảm':>15}")
    for name, row in sorted(out["features"].items(), key=lambda kv: -kv[1]["mlp"]):
        print(f"{name:<16}{row['mlp']:>10.4f}{row['lgbm']:>15.4f}  " + "#" * max(int(round(row['mlp'] * 400)), 0))
    return out

S7_RESULT = cached("s7_permutation_importance", s7)
'''

S8 = r'''
# S8 - chi phí phục vụ: thời gian chấm điểm MỘT khách (~1.000 ứng viên) trên 1 luồng CPU (chưa tính dựng đặc trưng, vốn giống nhau cho mọi mô hình)
def s8(n_users=200):
    torch.set_num_threads(1)
    model = copy.deepcopy(FINALS["mlp"][0].model).cpu().eval()
    sc = FINALS["mlp"][0]
    booster = FINALS["lgbm"][0].booster
    sample = test_groups[:n_users]
    def mlp_once(X):
        x = torch.tensor((X[:, sc.cols] - sc.mean) / sc.std, dtype=torch.float32)[None]
        with torch.no_grad():
            return model(x, torch.zeros(x.shape[:2], dtype=torch.bool))[0].numpy()
    def gbm_once(X):
        return booster.predict(X[:, COLS17], num_threads=1)
    out = {}
    for name, fn in (("mlp", mlp_once), ("lgbm", gbm_once)):
        for g in sample[:10]:
            fn(g["x"])                     # khởi động
        times = []
        for g in sample:
            t = time.perf_counter(); fn(g["x"]); times.append((time.perf_counter() - t) * 1000)
        out[name] = {"median_ms": float(np.median(times)), "p95_ms": float(np.percentile(times, 95)), "candidates": float(np.mean([len(g["items"]) for g in sample]))}
        print(f"{name:<5} trung vị {out[name]['median_ms']:.2f} ms | p95 {out[name]['p95_ms']:.2f} ms / khách ({out[name]['candidates']:.0f} ứng viên, 1 luồng CPU)")
    out["mlp"]["parameters"] = int(sum(p.numel() for p in model.parameters()))
    out["mlp"]["file_kb"] = (RESULTS_DIR / "mlp_listwise_pruned17.pt").stat().st_size / 1e3 if (RESULTS_DIR / "mlp_listwise_pruned17.pt").is_file() else None
    return out

S8_RESULT = cached("s8_latency", s8)
'''

DECIDE = r'''
def decide():
    rules = {}
    v = S2_RESULT["verdict"]
    rules["R1 hơn LightGBM với 8 seed"] = (bool(v["cải_thiện_đáng_kể"]), f"ΔNDCG@12 test {S2_RESULT['contrast']['test_ndcg@12']['mean']:+.4f} [CI lo {S2_RESULT['contrast']['test_ndcg@12']['lo']:+.4f}], ΔHit@12 {S2_RESULT['contrast']['test_hit@12']['mean']:+.4f}")
    deltas = {fs: S3_RESULT[fs]["contrast"]["test_ndcg@12"] for fs in S3_RESULT}
    r2 = all(d["mean"] > 0 for d in deltas.values()) and sum(d["lo"] > 0 for d in deltas.values()) >= 2
    rules["R2 đúng ở cả 4 bộ đặc trưng"] = (r2, ", ".join(f"{fs}: {d['mean']:+.4f} [{d['lo']:+.4f}]" for fs, d in deltas.items()))
    rules["R3 vững với siêu tham số"] = (S4_RESULT["share_ge_lightgbm"] >= 0.8, f"{S4_RESULT['share_ge_lightgbm']:.0%} cấu hình có NDCG@12 valid >= LightGBM 17 ({S4_RESULT['lightgbm17_valid']['NDCG@12']:.4f})")
    worst = {n: row["hit@12"]["lo"] for n, row in S5_RESULT.items() if n != "overall"}
    rules["R4 không kém ở các lát"] = (all(lo > -0.005 for lo in worst.values()), ", ".join(f"{n}: {lo:+.4f}" for n, lo in worst.items()))
    m10, g10 = S6_RESULT["mlp/every10"], S6_RESULT["lgbm/every10"]
    rules["R5 chèn cold vẫn dùng được"] = (m10["never_sold_hit100"] >= 0.02 and S6_RESULT["delta_overall_hit100/every10"]["lo"] > -0.01,
                                         f"never-sold Hit@100 MLP {m10['never_sold_hit100']:.4f} (LightGBM {g10['never_sold_hit100']:.4f}); Δ Hit@100 tổng {S6_RESULT['delta_overall_hit100/every10']['mean']:+.4f} [lo {S6_RESULT['delta_overall_hit100/every10']['lo']:+.4f}]")
    rules["R7 phục vụ < 50 ms/khách"] = (S8_RESULT["mlp"]["median_ms"] < 50, f"trung vị {S8_RESULT['mlp']['median_ms']:.2f} ms (LightGBM {S8_RESULT['lgbm']['median_ms']:.2f} ms)")
    for name, (ok, detail) in rules.items():
        print(f"[{'ĐẠT ' if ok else 'TRƯỢT'}] {name}: {detail}")
    overall = all(ok for ok, _ in rules.values())
    print("\n=> " + ("ĐẠT mọi tiêu chí đặt trước: có cơ sở thay reranker trong luận văn bằng MLP listwise (kèm các lưu ý ở docs E16)." if overall
                    else "CHƯA đạt mọi tiêu chí: giữ LightGBM làm mô hình chính, trình bày MLP như hướng cải tiến, hoặc xử lý các tiêu chí trượt trước khi thay."))
    (RESULTS_DIR / "study_decision.json").write_text(json.dumps({n: {"pass": bool(ok), "detail": d} for n, (ok, d) in rules.items()} | {"overall": overall}, ensure_ascii=False, indent=2), encoding="utf-8")
    return overall

DECISION = decide()
'''


def interleave_source() -> str:
    cells = json.loads(lab.NB03.read_text(encoding="utf-8"))["cells"]
    src = next("".join(c["source"]) for c in cells if c["cell_type"] == "code" and "def interleave_cold" in "".join(c["source"]))
    lines = src.splitlines()
    node = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "interleave_cold")
    return "\n".join(lines[node.lineno - 1:node.end_lineno])


def main() -> None:
    functions = lab.metric_functions()
    cells = [
        ("md", INTRO),
        ("code", lab.SETUP), ("code", lab.LOAD_GROUPS), ("code", lab.PROTOCOL), ("code", lab.LGBM), ("code", lab.NN),
        ("md", "## Mở rộng cho nghiên cứu\nĐánh giá theo lô, MLP cấu hình được, loss pointwise/listwise, LightGBM với loss khác. Kiểm tra tương đương: `fit_nn2` + `MLPConfigurable` mặc định phải tái hiện được kết quả MLP ở notebook 06 (cell dưới)."),
        ("code", EXTENSIONS + "\n\n# ---- interleave_cold: trích nguyên văn từ notebook 03 ----\n" + interleave_source()),
        ("code", r'''
# kiểm tra tương đương với notebook 06 trên seed đầu (valid/test của seed 0 ở docs/results/lab/mlp_listwise_pruned17.json); sai lệch nhỏ do GPU không tất định là bình thường
ref = load_result("mlp_listwise_pruned17")
if ref and not QUICK:
    t = time.time()
    scorer, best = fit_nn2(build_mlp, train_groups, COLS17, SEED, valid_groups=valid_groups, verbose=False)
    got = evaluate(valid_groups, scorer)[1]
    print(f"seed 0 (fit_nn2): best epoch {best}, valid Hit@12 {got['HitRate@12']:.4f} NDCG@12 {got['NDCG@12']:.4f} ({time.time() - t:.0f}s)")
    print(f"notebook 06 (3 seed, trung bình): valid Hit@12 {ref['valid']['HitRate@12']:.4f} NDCG@12 {ref['valid']['NDCG@12']:.4f}; epoch tốt nhất {[i['best'] for i in ref['info']]}")
else:
    print("bỏ qua kiểm tra tương đương (chưa có kết quả notebook 06 hoặc đang ở chế độ quick)")
'''),
        ("md", "## S1 — Tách nguyên nhân: loss hay mạng nơ-ron?\nCùng 17 đặc trưng, 3 seed. LightGBM: LambdaRank (hiện dùng), softmax XE-NDCG (listwise), nhị phân (pointwise). MLP: listwise softmax, pointwise BCE (trọng số dương √(neg/pos)). Ba đối chiếu: loss trong MLP, loss trong cây, họ mô hình ở cùng loss."),
        ("code", S1),
        ("md", "## S2 — Độ ổn định với nhiều seed hơn (R1)"), ("code", S2),
        ("md", "## S3 — Có phụ thuộc bộ đặc trưng không? (R2)\n24 / 17 / 15 / 9 đặc trưng; mỗi bộ chạy MLP và LightGBM trên đúng bộ đó."), ("code", S3),
        ("md", "## S4 — Độ nhạy siêu tham số (R3)\nĐổi từng tham số một quanh cấu hình gốc (hidden 128, 2 lớp, dropout 0,1, lr 1e-3, wd 1e-2). Chỉ đo trên `valid` (fit + dừng sớm, không refit) nên không dùng test để chọn cấu hình."), ("code", S4),
        ("md", "## Dữ liệu phụ cho S5–S7"), ("code", META),
        ("md", "## Model cuối cho S5–S8\nHuấn luyện trên selection+valid với số epoch/vòng lấy từ S2 (1,1× trung vị), 3 seed mỗi họ; chỉ số theo khách được lấy trung bình qua seed."), ("code", FINALS),
        ("md", "## S5 — Theo lát (R4)\nCác lát định nghĩa y như E12a: *warm* (tower degree > 0), *strict-cold* (degree = 0), *never-sold* (chưa có giao dịch nào trước cutoff), *mua lại* (item đã nằm trong lịch sử khách), *khám phá*. Cột Δ là MLP − LightGBM."), ("code", S5),
        ("md", "## S6 — Chèn vị trí cold (R5)\nLặp lại E11: cứ `N` vị trí dành một chỗ cho item của kênh cold."), ("code", S6),
        ("md", "## S7 — Giải thích bằng permutation importance (R6)\nXáo trộn một đặc trưng giữa các ứng viên của cùng một khách rồi đo NDCG@12 test giảm bao nhiêu. Đặc trưng nào làm điểm giảm nhiều là đặc trưng mô hình dựa vào. So MLP với LightGBM bằng cùng một phép đo."), ("code", S7),
        ("md", "## S8 — Chi phí phục vụ (R7)"), ("code", S8),
        ("md", "## Kết luận theo tiêu chí đặt trước"), ("code", DECIDE),
    ]
    path = lab.NOTEBOOKS / "10_hm_mlp_study.ipynb"
    notebook = lab.to_notebook("10_hm_mlp_study", cells, functions)
    kept = lab.keep_outputs(notebook, path)
    path.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote 10_hm_mlp_study", f"(giữ output của {kept} cell không đổi)" if kept else "")


if __name__ == "__main__":
    main()
