"""Sinh notebook 12 - bảng so sánh đầy đủ theo phương pháp negative sampling 1+99.

    python scripts/build_hm_sampled_notebook.py

Bảng A: model được chọn (MLP listwise) và mọi model khác, huấn luyện trên toàn bộ dữ liệu (dùng lại model đã lưu, chỉ suy luận).
Bảng B: nghiên cứu bóc tách (nhóm đặc trưng, loss, họ mô hình) huấn luyện lại trên MỘT PHẦN dữ liệu (mặc định 50% nhóm selection/valid), có model tham chiếu cùng phần.
Bảng C: bóc tách modality ở mức tower (từ notebook 11, mục M3b).
"""
from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


lab = load("lab_builder", "build_hm_rerank_lab_notebooks.py")
study = load("study_builder", "build_hm_rerank_study_notebook.py")

INTRO = """# 12 — So sánh đầy đủ theo phương pháp negative sampling (1 positive + 99 negative)

## Phương pháp đo
Với mỗi cặp **(khách, sản phẩm khách thật sự mua ở tuần test)** ta lấy thêm **99 sản phẩm ngẫu nhiên khách không mua** (loại hết sản phẩm khách từng mua và sản phẩm mục tiêu), trộn thành danh sách 100 sản phẩm và để mô hình chấm điểm. Chỉ số:

* **HitRate@10** = tỉ lệ cặp mà sản phẩm thật nằm trong 10 vị trí đầu của 100 (chọn bừa = 0,100);
* **NDCG@10**, **MRR** = thưởng thêm khi sản phẩm thật nằm càng cao;
* **± CI95** = khoảng tin cậy tính theo từng khách (các cặp của cùng một khách không độc lập).

Hai kiểu negative: **uniform** (rút đều trong catalog — dễ, vì phần lớn sản phẩm đã ngừng bán nên một mô hình chỉ biết "đang bán chạy" cũng đạt điểm cao) và **popularity** (rút theo độ phổ biến — khó hơn, sát thực tế hơn). **Luôn đọc cạnh các baseline random / popularity / recent_popularity** và **không so số này với số full-ranking** (E12): hai phép đo trả lời hai câu hỏi khác nhau (xếp đúng thứ tự trong 100 sản phẩm so với tìm đúng trong 105.542 sản phẩm).

## Ba bảng
* **A** — model được chọn (MLP listwise) và các model khác, huấn luyện trên **toàn bộ** dữ liệu. Chỉ suy luận bằng model đã lưu ở `docs/results/lab/`, không huấn luyện lại.
* **B** — nghiên cứu bóc tách (bỏ nhóm đặc trưng, đổi loss, đổi họ mô hình) huấn luyện lại trên **một phần dữ liệu** (mặc định 50% số khách ở cửa sổ selection và valid; `HM_SAMPLED_SUBSET`). Có model tham chiếu cùng phần dữ liệu nên chênh lệch đọc được; không so tuyệt đối với bảng A.
* **C** — bóc tách ID / text / ảnh ở mức tower (đọc kết quả notebook 11, mục M3b).

Tập negative của bảng A và B giống hệt nhau (dựng bằng đúng hàm của notebook 03 trên cửa sổ test, seed cố định), nên mọi hàng so ghép cặp được. Mô hình đang phục vụ (`reranker_lgbm.txt`, 24 đặc trưng) được chấm lại như một kiểm tra: phải ra đúng số ở E13.

""" + lab.HOW_TO_RUN

SAMPLED_SETUP = r'''
# ---- tập negative sampling của cửa sổ test: dựng bằng nguyên hàm build_window của notebook 03 (sampled=True), lưu cache ----
SAMPLED_CACHE = [Path(p) for p in (os.getenv("HM_SAMPLED_CACHE"), DATA_DIR / "rerank_sampled_test.pkl", "/kaggle/working/rerank_sampled_test.pkl", "rerank_sampled_test.pkl") if p]

def build_sampled_from_notebook_03():
    paths = [Path("03_hm_reranking_evaluation.ipynb")] + ([ROOT / "notebooks" / "03_hm_reranking_evaluation.ipynb"] if ROOT else [])
    nb03 = next((p for p in paths if p.is_file()), None)
    assert nb03 is not None and os.getenv("HM_RETRIEVAL_DIR"), "cần notebook 03 và HM_RETRIEVAL_DIR (best_retrieval.pt + best_retrieval_refit.pt)"
    os.environ.setdefault("HM_DATA_DIR", str(DATA_DIR))
    os.environ.setdefault("HM_RERANK_DIR", str(RESULTS_DIR / "_nb03_tmp"))
    cells = json.loads(nb03.read_text(encoding="utf-8"))["cells"]
    ns = {"__name__": "__build_sampled__"}
    for i, cell in enumerate(cells[:17]):
        if cell["cell_type"] == "code" and i != 12:
            exec(compile("".join(cell["source"]), f"<nb03 cell {i}>", "exec"), ns)
    train, selection, valid, test = ns["train"], ns["selection"], ns["valid"], ns["test"]
    context = {u: train.get(u, []) + selection.get(u, []) + valid.get(u, []) for u in test}
    groups, cache = ns["build_window"]("test", context, test, ns["towers"]["refit"], sampled=True)
    return {"cache": cache, "n_groups": len(groups), "degree": np.asarray(ns["towers"]["refit"]["degree"])}

sampled_file = next((p for p in SAMPLED_CACHE if p.is_file()), None)
if sampled_file is None:
    t0 = time.time()
    SAMPLED = build_sampled_from_notebook_03()
    sampled_file = SAMPLED_CACHE[0] if SAMPLED_CACHE else Path("rerank_sampled_test.pkl")
    try:
        sampled_file.write_bytes(pickle.dumps(SAMPLED, protocol=4))
    except OSError:
        sampled_file = Path("rerank_sampled_test.pkl"); sampled_file.write_bytes(pickle.dumps(SAMPLED, protocol=4))
    print(f"đã dựng tập negative sampling trong {time.time() - t0:.0f}s -> {sampled_file}")
else:
    SAMPLED = pickle.loads(sampled_file.read_bytes())
    print("nạp tập negative sampling từ", sampled_file)
CACHES, N_USERS, DEGREE = SAMPLED["cache"], SAMPLED["n_groups"], SAMPLED["degree"]
for strategy, c in CACHES.items():
    print(f"{strategy:<11}: {len(c['cands']):,} cặp | mỗi cặp {c['cands'].shape[1]} sản phẩm (1 thật + {c['cands'].shape[1] - 1} ngẫu nhiên) | {len(set(c['user'].tolist())):,} khách")
POSITIVE_WARM = {s: DEGREE[c["cands"][:, 0]] > 0 for s, c in CACHES.items()}
'''

SCORING = r'''
# ---- chấm điểm: mỗi "scorer" nhận X (P, 100, 24 đặc trưng) và trả điểm (P, 100) ----
@@SAMPLED_FUNCTIONS@@

COLS_ALL = {name: i for i, name in enumerate(FEATURES_V2)}
FROM_COLUMNS = [COLS_ALL[f"from_{n}"] for n in ("tower", "recent", "repeat", "new", "content", "popular", "cold")]

class _Rand:
    def __init__(self, seed): self.rng = np.random.default_rng(seed)
    def __call__(self, X, raw): return self.rng.random(raw.shape)

BASELINES = {
    "random": _Rand(SEED),
    "popularity (bán nhiều toàn thời gian)": lambda X, raw: X[..., COLS_ALL["log_pop_all"]],
    "recent_popularity (bán chạy 7 ngày trước)": lambda X, raw: X[..., COLS_ALL["log_pop_recent"]],
    "tower thuần (chưa có reranker)": lambda X, raw: raw,
}

def lgbm_scorer(path, cols):
    booster = lgb.Booster(model_file=str(path))
    return lambda X, raw: booster.predict(X.reshape(-1, X.shape[-1])[:, cols], num_threads=4).reshape(X.shape[:-1])

def nn_scorer_from_model(model, cols, mean, std):
    model.eval()
    @torch.no_grad()
    def score(X, raw):
        out = []
        for s in range(0, len(X), 256):
            x = torch.tensor((X[s:s + 256][..., cols] - mean) / std, dtype=torch.float32, device=DEVICE)
            out.append(model(x, torch.zeros(x.shape[:2], dtype=torch.bool, device=DEVICE)).cpu().numpy())
        return np.concatenate(out)
    return score

def nn_scorer_from_file(path, build):
    ck = torch.load(path, map_location=DEVICE, weights_only=False)
    model = build(len(ck["column_indices"])).to(DEVICE)
    model.load_state_dict(ck["state_dict"])
    return nn_scorer_from_model(model, ck["column_indices"], ck["mean"], ck["std"])

def gated(scorer):
    """Hệ thống thật: sản phẩm ngoài tập ứng viên (không thuộc kênh nào) không bao giờ được gợi ý -> điểm -1e9. Xấp xỉ recall của tập ứng viên."""
    return lambda X, raw: np.where(X[..., FROM_COLUMNS].max(-1) > 0, scorer(X, raw), -1e9)

SCORE_CACHE = {}
def scores_of(name, scorer, strategy):
    key = (name, strategy)
    if key not in SCORE_CACHE:
        c = CACHES[strategy]
        SCORE_CACHE[key] = np.asarray(scorer(c["X"], c["raw"]))
    return SCORE_CACHE[key]

def ranks_of(scores):
    pos, neg = scores[:, :1], scores[:, 1:]
    return (neg > pos).sum(1) + 0.5 * (neg == pos).sum(1)

def metrics(name, scorer, strategy, mask=None):
    c = CACHES[strategy]
    keep = np.ones(len(c["cands"]), dtype=bool) if mask is None else mask
    ranks = ranks_of(scores_of(name, scorer, strategy))[keep]
    hit10 = (ranks < 10).astype("float64")
    return {"pairs": int(keep.sum()), "HR@10": float(hit10.mean()), "HR@10_ci": cluster_ci(hit10, c["user"][keep], N_USERS),
            "HR@20": float((ranks < 20).mean()), "NDCG@10": float(np.where(ranks < 10, 1 / np.log2(ranks + 2), 0).mean()), "MRR": float((1 / (ranks + 1)).mean())}

def paired_hr10(name_a, scorer_a, name_b, scorer_b, strategy, mask=None):
    """HR@10(a) - HR@10(b) ghép cặp theo từng cặp (khách, item) + CI95 theo khách."""
    c = CACHES[strategy]
    keep = np.ones(len(c["cands"]), dtype=bool) if mask is None else mask
    ha = (ranks_of(scores_of(name_a, scorer_a, strategy))[keep] < 10).astype("float64")
    hb = (ranks_of(scores_of(name_b, scorer_b, strategy))[keep] < 10).astype("float64")
    d = ha - hb
    return float(d.mean()), cluster_ci(d, c["user"][keep], N_USERS)
'''

TABLE_A = r'''
# ---- Bảng A: model được chọn và các model khác (toàn bộ dữ liệu, chỉ suy luận bằng model đã lưu) ----
LAB = RESULTS_DIR if (RESULTS_DIR / "reranker_lgbm_full24.txt").is_file() else (ROOT / "docs" / "results" / "lab")
PROD = ROOT / "docs" / "results" / "reranker_lgbm.txt"
C24, C17, C15 = cols_of("full24"), cols_of("pruned17"), cols_of("compact15")
build_set_transformer = lambda n: SetTransformerRanker(n)
build_dcn = lambda n: DCNv2Ranker(n)
CHOSEN = "MLP listwise (17 đặc trưng)  <- ĐƯỢC CHỌN"
MODELS = {**BASELINES,
          "LightGBM 24 đặc trưng (đang phục vụ)": lgbm_scorer(PROD, C24),
          "LightGBM 24 đặc trưng (huấn luyện lại)": lgbm_scorer(LAB / "reranker_lgbm_full24.txt", C24),
          "LightGBM 17 đặc trưng": lgbm_scorer(LAB / "reranker_lgbm_pruned17.txt", C17),
          "LightGBM 15 đặc trưng": lgbm_scorer(LAB / "reranker_lgbm_compact15.txt", C15),
          "DCN-v2 (17 đặc trưng)": nn_scorer_from_file(LAB / "dcn_v2_pruned17.pt", build_dcn),
          "Set-Transformer (17 đặc trưng)": nn_scorer_from_file(LAB / "set_transformer_pruned17.pt", build_set_transformer),
          CHOSEN: nn_scorer_from_file(LAB / "mlp_listwise_pruned17.pt", build_mlp)}
MODELS["[hệ thống thật] LightGBM 24 + chỉ gợi ý trong tập ứng viên"] = gated(MODELS["LightGBM 24 đặc trưng (đang phục vụ)"])
MODELS["[hệ thống thật] MLP listwise + chỉ gợi ý trong tập ứng viên"] = gated(MODELS[CHOSEN])

def table_a():
    rows = {}
    for name, fn in MODELS.items():
        rows[name] = {}
        for strategy in CACHES:
            for sl, mask in (("overall", None), ("warm", POSITIVE_WARM[strategy]), ("cold", ~POSITIVE_WARM[strategy])):
                rows[name][f"{strategy}/{sl}"] = metrics(name, fn, strategy, mask)
        for strategy in CACHES:
            rows[name][f"{strategy}/delta_vs_chosen"] = paired_hr10(name, fn, CHOSEN, MODELS[CHOSEN], strategy) if name != CHOSEN else None
    return rows

TA = cached("sampled_table_a", table_a)
for strategy in CACHES:
    pairs = TA[CHOSEN][f"{strategy}/overall"]["pairs"]
    print(f"\n===== Negative {strategy} | {pairs:,} cặp | HR@10 của chọn bừa = 0,100 =====")
    print(f"{'mô hình':<62}{'HR@10 ± CI95':>16}{'NDCG@10':>9}{'MRR':>7}{'HR@20':>7}{'warm':>7}{'cold':>7}   Δ HR@10 so với model chọn [CI95]")
    for name, r in TA.items():
        o, w, c_ = r[f"{strategy}/overall"], r[f"{strategy}/warm"], r[f"{strategy}/cold"]
        d = r[f"{strategy}/delta_vs_chosen"]
        dtxt = f"{d[0]:+.4f} ± {d[1]:.4f}" if d else "-"
        print(f"{name:<62}{o['HR@10']:>9.3f} ±{o['HR@10_ci']:.3f}{o['NDCG@10']:>9.3f}{o['MRR']:>7.3f}{o['HR@20']:>7.3f}{w['HR@10']:>7.3f}{c_['HR@10']:>7.3f}   {dtxt}")
'''

SUBSET = r'''
# ---- Bảng B: bóc tách trên MỘT PHẦN dữ liệu ----
SUBSET_FRACTION = float(os.getenv("HM_SAMPLED_SUBSET", "0.5"))
def take(groups, fraction, seed):
    rng = np.random.default_rng(seed)
    keep = sorted(rng.choice(len(groups), max(int(len(groups) * fraction), 50), replace=False))
    return [groups[i] for i in keep]

sub_train, sub_valid = take(train_groups, SUBSET_FRACTION, 1), take(valid_groups, SUBSET_FRACTION, 2)
usable = sum(bool(g["truth"] & set(g["items"].tolist())) for g in sub_train)
print(f"phần dữ liệu dùng để bóc tách: {len(sub_train)} nhóm selection ({usable} có nhãn trong union) + {len(sub_valid)} nhóm valid ({SUBSET_FRACTION:.0%}); đánh giá trên TOÀN BỘ cặp test như bảng A")

GROUP_DROPS = {"bỏ điểm tower": FEATURE_GROUPS["tower"], "bỏ phổ biến/thời gian": FEATURE_GROUPS["popularity_time"], "bỏ nội dung CLIP": FEATURE_GROUPS["content"],
               "bỏ gu/giá": FEATURE_GROUPS["taste_price"], "bỏ mua lại/cold": FEATURE_GROUPS["repeat_cold"]}
def lgbm_two_stage(cols, objective="lambdarank"):
    fit = fit_lgbm if objective == "lambdarank" else fit_lgbm_obj(objective)
    scorer, best = fit(sub_train, cols, SEED, valid_groups=sub_valid)
    refit, _ = fit(sub_train + sub_valid, cols, SEED, budget=max(math.ceil(best * 1.1), 10))
    return lambda X, raw: refit.booster.predict(X.reshape(-1, X.shape[-1])[:, cols], num_threads=4).reshape(X.shape[:-1])

def mlp_two_stage(cols, loss="listwise"):
    scorer, best = fit_nn2(build_mlp, sub_train, cols, SEED, valid_groups=sub_valid, loss=loss, verbose=False)
    refit, _ = fit_nn2(build_mlp, sub_train + sub_valid, cols, SEED, budget=max(math.ceil(best * 1.1), 3), loss=loss, verbose=False)
    return nn_scorer_from_model(refit.model, refit.cols, refit.mean, refit.std)

def table_b():
    t0, scorers = time.time(), {}
    def add(label, fn):
        scorers[label] = fn(); print(f"  {label:<48} xong ({time.time() - t0:.0f}s)", flush=True)
    # 1) nhóm đặc trưng (LightGBM LambdaRank)
    add("LightGBM · đủ 24 đặc trưng (tham chiếu)", lambda: lgbm_two_stage(C24))
    add("LightGBM · bỏ 7 cờ nguồn (= 17 đặc trưng)", lambda: lgbm_two_stage(C17))
    for label, drop in GROUP_DROPS.items():
        add(f"LightGBM · {label}", lambda d=drop: lgbm_two_stage([COLS_ALL[f] for f in FEATURES_V2 if f not in d]))
    add("LightGBM · 15 đặc trưng rút gọn", lambda: lgbm_two_stage(C15))
    add("LightGBM · chỉ 7 đặc trưng kiểu v1", lambda: lgbm_two_stage([COLS_ALL[f] for f in FEATURES_V1_LIKE]))
    # 2) loss (cùng 17 đặc trưng)
    add("LightGBM · loss softmax XE-NDCG", lambda: lgbm_two_stage(C17, "rank_xendcg"))
    add("LightGBM · loss nhị phân (pointwise)", lambda: lgbm_two_stage(C17, "binary"))
    add("MLP · loss pointwise BCE", lambda: mlp_two_stage(C17, "pointwise"))
    # 3) họ mô hình / bộ đặc trưng của MLP listwise
    for fs in ("full24", "pruned17", "compact15"):
        add(f"MLP listwise · {fs}", lambda fs=fs: mlp_two_stage(cols_of(fs)))
    out = {}
    for name, fn in scorers.items():
        out[name] = {}
        for strategy in CACHES:
            out[name][f"{strategy}/overall"] = metrics("B:" + name, fn, strategy)
            out[name][f"{strategy}/warm"] = metrics("B:" + name, fn, strategy, POSITIVE_WARM[strategy])
            out[name][f"{strategy}/cold"] = metrics("B:" + name, fn, strategy, ~POSITIVE_WARM[strategy])
    ref = scorers["LightGBM · đủ 24 đặc trưng (tham chiếu)"]
    for name, fn in scorers.items():
        for strategy in CACHES:
            out[name][f"{strategy}/delta_vs_ref"] = paired_hr10("B:" + name, fn, "B:ref", ref, strategy) if name != "LightGBM · đủ 24 đặc trưng (tham chiếu)" else None
    return out

TB = cached(f"sampled_table_b_{int(SUBSET_FRACTION * 100)}pct", table_b)
for strategy in CACHES:
    print(f"\n===== Bảng B (bóc tách trên {SUBSET_FRACTION:.0%} dữ liệu) | negative {strategy} | tham chiếu = LightGBM đủ 24 đặc trưng cùng phần dữ liệu =====")
    print(f"{'cấu hình':<52}{'HR@10 ± CI95':>16}{'NDCG@10':>9}{'MRR':>7}{'warm':>7}{'cold':>7}   Δ HR@10 so với tham chiếu [CI95]")
    for name, r in TB.items():
        o, w, c_ = r[f"{strategy}/overall"], r[f"{strategy}/warm"], r[f"{strategy}/cold"]
        d = r[f"{strategy}/delta_vs_ref"]
        dtxt = f"{d[0]:+.4f} ± {d[1]:.4f}" if d else "-"
        print(f"{name:<52}{o['HR@10']:>9.3f} ±{o['HR@10_ci']:.3f}{o['NDCG@10']:>9.3f}{o['MRR']:>7.3f}{w['HR@10']:>7.3f}{c_['HR@10']:>7.3f}   {dtxt}")
'''

TABLE_C = r'''
# ---- Bảng C: bóc tách ID / text / ảnh ở mức tower (kết quả notebook 11, mục M3b, một nửa số khách test) ----
TOP = (ROOT / "docs" / "results") if ROOT else RESULTS_DIR.parent
path = TOP / "modality" / "analysis_m3b_knockout_sampled.json"
if path.is_file():
    TC = json.loads(path.read_text(encoding="utf-8"))
    print(f"{'tower với các nguồn':<38}{'uniform HR@10':>14}{'warm':>7}{'cold':>7}   {'popularity HR@10':>17}{'warm':>7}{'cold':>7}")
    for label, r in TC.items():
        g = lambda st, sl: r[f"{st}/{sl}"]["HitRate@10"]
        print(f"{label:<38}{g('uniform', 'overall'):>14.3f}{g('uniform', 'warm'):>7.3f}{g('uniform', 'cold'):>7.3f}   {g('popularity', 'overall'):>17.3f}{g('popularity', 'warm'):>7.3f}{g('popularity', 'cold'):>7.3f}")
else:
    print("chưa có analysis_m3b_knockout_sampled.json - chạy notebook 11 trước (mục M3b)")
'''

EXPORT = r'''
# ---- xuất bảng markdown để dán vào báo cáo ----
OUT = TOP / "sampled" / ("quick" if QUICK else "")
OUT.mkdir(parents=True, exist_ok=True)
fmt = lambda x: f"{x:.3f}".replace(".", ",")
lines = ["# Bảng so sánh theo negative sampling 1+99 (test)\n"]
for strategy in CACHES:
    lines += [f"\n## Bảng A - negative {strategy} ({TA[CHOSEN][f'{strategy}/overall']['pairs']:,} cặp; chọn bừa HR@10 = 0,100)\n",
              "| Mô hình | HR@10 ± CI95 | NDCG@10 | MRR | HR@10 warm | HR@10 cold | Δ HR@10 so với model chọn |", "|---|--:|--:|--:|--:|--:|---|"]
    for name, r in TA.items():
        o, d = r[f"{strategy}/overall"], r[f"{strategy}/delta_vs_chosen"]
        lines.append(f"| {name} | {fmt(o['HR@10'])} ± {fmt(o['HR@10_ci'])} | {fmt(o['NDCG@10'])} | {fmt(o['MRR'])} | {fmt(r[f'{strategy}/warm']['HR@10'])} | {fmt(r[f'{strategy}/cold']['HR@10'])} | " + (f"{d[0]:+.4f} ± {d[1]:.4f}".replace(".", ",") if d else "–") + " |")
for strategy in CACHES:
    lines += [f"\n## Bảng B - bóc tách trên {SUBSET_FRACTION:.0%} dữ liệu, negative {strategy} (tham chiếu: LightGBM đủ 24 đặc trưng cùng phần dữ liệu)\n",
              "| Cấu hình | HR@10 ± CI95 | NDCG@10 | MRR | HR@10 warm | HR@10 cold | Δ HR@10 so với tham chiếu |", "|---|--:|--:|--:|--:|--:|---|"]
    for name, r in TB.items():
        o, d = r[f"{strategy}/overall"], r[f"{strategy}/delta_vs_ref"]
        lines.append(f"| {name} | {fmt(o['HR@10'])} ± {fmt(o['HR@10_ci'])} | {fmt(o['NDCG@10'])} | {fmt(o['MRR'])} | {fmt(r[f'{strategy}/warm']['HR@10'])} | {fmt(r[f'{strategy}/cold']['HR@10'])} | " + (f"{d[0]:+.4f} ± {d[1]:.4f}".replace(".", ",") if d else "–") + " |")
if path.is_file():
    lines += ["\n## Bảng C - bóc tách ID / text / ảnh ở mức tower (một nửa số khách test)\n", "| Tower với các nguồn | HR@10 uniform | warm | cold | HR@10 popularity | warm | cold |", "|---|--:|--:|--:|--:|--:|--:|"]
    for label, r in TC.items():
        g = lambda st, sl: fmt(r[f"{st}/{sl}"]["HitRate@10"])
        lines.append(f"| {label} | {g('uniform', 'overall')} | {g('uniform', 'warm')} | {g('uniform', 'cold')} | {g('popularity', 'overall')} | {g('popularity', 'warm')} | {g('popularity', 'cold')} |")
(OUT / "sampled_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("đã ghi", OUT / "sampled_comparison.md")
'''


def sampled_functions() -> str:
    cells = json.loads(lab.NB03.read_text(encoding="utf-8"))["cells"]
    src = next("".join(c["source"]) for c in cells if c["cell_type"] == "code" and "def cluster_ci" in "".join(c["source"]))
    lines = src.splitlines()
    node = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "cluster_ci")
    return "\n".join(lines[node.lineno - 1:node.end_lineno])


def main() -> None:
    functions = lab.metric_functions()
    cells = [
        ("md", INTRO),
        ("code", lab.SETUP), ("code", lab.LOAD_GROUPS), ("code", lab.PROTOCOL), ("code", lab.LGBM), ("code", lab.NN),
        ("md", "## Mô hình và hàm huấn luyện dùng chung với notebook 06–10"),
        ("code", lab.MLP_CODE), ("code", lab.TRANSFORMER_CODE), ("code", lab.DCN_CODE), ("code", study.EXTENSIONS),
        ("code", "FEATURE_GROUPS = {\n" + "\n".join(f'    "{k}": {v!r},' for k, v in (
            ("tower", ["tower_z", "tower_logrank"]), ("popularity_time", ["log_pop_all", "log_pop_recent", "recent_share", "age_days", "seen_before"]),
            ("content", ["content_anchor", "content_mean"]), ("taste_price", ["type_aff", "dept_aff", "colour_aff", "same_type_last", "log_price_ratio"]),
            ("repeat_cold", ["repeat_count", "is_cold", "launch_prior"]))) + "\n}\nFEATURES_V1_LIKE = [\"tower_z\", \"log_pop_all\", \"content_anchor\", \"from_tower\", \"from_popular\", \"from_repeat\", \"from_content\"]"),
        ("md", "## Tập negative sampling của cửa sổ test"), ("code", SAMPLED_SETUP),
        ("md", "## Hàm chấm điểm và chỉ số"), ("code", SCORING.replace("@@SAMPLED_FUNCTIONS@@", sampled_functions())),
        ("md", "## Bảng A — model được chọn so với các model khác (toàn bộ dữ liệu)\nMô hình đang phục vụ được chấm lại để đối chiếu với E13 (uniform ≈ 0,906, popularity ≈ 0,653). Hai hàng `[hệ thống thật]` cho điểm −∞ với mọi sản phẩm ngoài tập ứng viên (hệ thống thật không bao giờ gợi ý chúng), nên số ≈ độ phủ của tập ứng viên, không phải khả năng xếp hạng thuần."),
        ("code", TABLE_A),
        ("md", "## Bảng B — nghiên cứu bóc tách trên một phần dữ liệu\nHuấn luyện lại từng cấu hình trên một phần nhóm selection/valid (1 seed), rồi chấm trên toàn bộ cặp test. Gồm: bỏ từng nhóm đặc trưng, rút gọn đặc trưng, đổi loss (LambdaRank / softmax / nhị phân, MLP listwise / pointwise), MLP trên 3 bộ đặc trưng."),
        ("code", SUBSET),
        ("md", "## Bảng C — bóc tách ID / text / ảnh"), ("code", TABLE_C),
        ("md", "## Xuất bảng markdown"), ("code", EXPORT),
    ]
    path = lab.NOTEBOOKS / "12_hm_sampled_comparison.ipynb"
    notebook = lab.to_notebook("12_hm_sampled_comparison", cells, functions)
    kept = lab.keep_outputs(notebook, path)
    path.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote 12_hm_sampled_comparison", f"(giữ output của {kept} cell không đổi)" if kept else "")


if __name__ == "__main__":
    main()
