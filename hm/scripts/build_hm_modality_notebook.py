"""Sinh notebook 11 - phân tích đóng góp của ID / text / ảnh (modality) cho báo cáo.

    python scripts/build_hm_modality_notebook.py

Dùng lại nguyên văn các cell dữ liệu/mô hình/xếp hạng của notebook 02 (exec trong cùng namespace), nên số liệu so được với E8.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("lab_builder", HERE / "build_hm_rerank_lab_notebooks.py")
lab = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lab)

INTRO = """# 11 — Hình, text và ID đóng góp gì cho gợi ý? (phân tích cho báo cáo)

Hệ thống dựng vector của mỗi sản phẩm từ ba nguồn: **ID** (embedding học được từ lịch sử mua), **text** (Jina CLIP v2 trên tên + mô tả) và **ảnh** (Jina CLIP v2 trên ảnh sản phẩm). Notebook này trả lời, theo bốn góc độ độc lập:

| # | Câu hỏi | Cách đo | Cần huấn luyện lại? |
|---|---|---|---|
| M1 | Embedding text và embedding ảnh **mã hóa điều gì**? | Với mỗi sản phẩm, 10 sản phẩm gần nhất theo embedding có cùng loại / nhóm / bộ phận / màu / hoạ tiết bao nhiêu % | không |
| M2 | Trong tower đã huấn luyện, **mỗi nguồn chiếm bao nhiêu** trong vector sản phẩm? | Độ lớn từng thành phần (ID, text, ảnh) với sản phẩm đã bán nhiều (warm) và chưa bán (cold) | không |
| M3 | Tower **dựa vào nguồn nào**? | Tắt từng nguồn lúc suy luận (không huấn luyện lại) rồi đo lại chất lượng | không |
| M4 | Nếu **chỉ có một nguồn** thì kém đi bao nhiêu? | Huấn luyện lại cả tower với `id` / `text` / `image` / `multimodal` (notebook 02, cùng cấu hình), đọc kết quả | có — **chưa thực hiện, nằm ngoài kết quả cuối** (script `scripts/run_modality_ablation.py` đã sẵn) |
| M5 | Với sản phẩm **chưa từng bán** (cold-start thật), text hay ảnh giúp nhiều hơn? | Xếp hạng trong nhóm sản phẩm chưa bán bằng độ giống với lịch sử khách, dùng text / ảnh / cả hai | không |

M3 chỉ đo *mức phụ thuộc* của một mô hình đã học cùng lúc cả ba nguồn (các trọng số đã thích nghi với nhau), còn bằng chứng nhân quả về giá trị của từng nguồn sẽ đến từ M4, hiện chưa chạy nên báo cáo (E16) nêu rõ đây là hạn chế. Mọi kết quả nằm ở `docs/results/modality/` để dán vào báo cáo.

""" + """Chạy: cần `data/hm/` (items, embedding, dữ liệu giao dịch) và `checkpoints/best_retrieval_refit.pt` (tower multimodal đã huấn luyện). Các mục M1–M3, M5 chạy trên CPU (đặt `CUDA_VISIBLE_DEVICES=` để chắc chắn, ~10 phút); M4 chỉ đọc kết quả của lần chạy ablation."""

SETUP = r'''
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "notebooks").is_dir())
DATA = ROOT / "data" / "hm"
RESULTS = ROOT / "docs" / "results" / "modality"
RESULTS.mkdir(parents=True, exist_ok=True)
CKPT = Path(os.getenv("HM_TOWER_CKPT", str(ROOT / "checkpoints" / "best_retrieval_refit.pt")))
torch.set_num_threads(int(os.getenv("HM_ANALYSIS_THREADS", "4")))

# Nạp dữ liệu, thống kê bán hàng, lớp Tower và hàm xếp hạng/đánh giá từ notebook 02 (nguyên văn, cùng namespace)
os.environ.setdefault("HM_DATA_DIR", str(DATA))
os.environ.setdefault("HM_OUTPUT_DIR", str(RESULTS / "_tmp"))
os.environ["HM_MODALITY"] = "multimodal"
_cells = json.loads((ROOT / "notebooks" / "02_hm_retrieval.ipynb").read_text(encoding="utf-8"))["cells"]
for _i in (2, 3, 5, 6, 8, 12, 13):      # imports+cấu hình, đọc embedding, dữ liệu+thống kê, Tower, xếp hạng+metric, chấm 1+99
    exec(compile("".join(_cells[_i]["source"]), f"<nb02 cell {_i}>", "exec"), globals())
print("device:", device)
'''

M1 = r'''
# M1 - text và ảnh mã hóa điều gì? Với 10.000 sản phẩm ngẫu nhiên, lấy 10 láng giềng gần nhất (cosine) trong toàn catalog
# và đo tỉ lệ láng giềng cùng thuộc tính. "Ngẫu nhiên" = xác suất hai sản phẩm bất kỳ cùng giá trị thuộc tính.
ATTRS = {"product_type_name": "cùng loại (131)", "product_group_name": "cùng nhóm lớn (19)", "department_name": "cùng bộ phận (250)",
         "colour_group_name": "cùng màu (50)", "graphical_appearance_name": "cùng hoạ tiết (30)"}
nz = lambda x: x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-8)
EMB = {"text": nz(text_raw), "image": nz(image_raw)}
EMB["text+image"] = nz(EMB["text"] + EMB["image"])        # đúng cách notebook 03 dựng vector nội dung
codes = {a: items[a].fill_null("?").to_numpy() for a in ATTRS}
codes = {a: np.unique(v, return_inverse=True)[1] for a, v in codes.items()}
chance = {a: float(((np.bincount(c) / len(c)) ** 2).sum()) for a, c in codes.items()}

def knn_ids(matrix, queries, k=10, chunk=500):
    base = torch.tensor(matrix)
    out = []
    for s in range(0, len(queries), chunk):
        q = base[queries[s:s + chunk]]
        sims = q @ base.T
        sims[torch.arange(len(q)), torch.tensor(queries[s:s + chunk])] = -2          # loại chính nó
        out.append(torch.topk(sims, k, dim=1).indices.numpy())
    return np.concatenate(out)

rng = np.random.default_rng(0)
queries = rng.choice(N_ITEMS, 10000, replace=False)
t0, neighbours, m1 = time.time(), {}, {"precision@10": {}, "chance": chance}
for name, matrix in EMB.items():
    neighbours[name] = knn_ids(matrix, queries)
    m1["precision@10"][name] = {a: float((codes[a][neighbours[name]] == codes[a][queries][:, None]).mean()) for a in ATTRS}
    print(f"{name:<11} kNN xong ({time.time() - t0:.0f}s)", flush=True)
overlap = float(np.mean([len(set(a) & set(b)) / 10 for a, b in zip(neighbours["text"], neighbours["image"])]))
m1["knn_overlap_text_vs_image@10"] = overlap

print(f"\n{'thuộc tính':<22}{'ngẫu nhiên':>11}{'text':>9}{'ảnh':>9}{'text+ảnh':>10}")
for a, label in ATTRS.items():
    print(f"{label:<22}{chance[a]:>11.3f}{m1['precision@10']['text'][a]:>9.3f}{m1['precision@10']['image'][a]:>9.3f}{m1['precision@10']['text+image'][a]:>10.3f}")
print(f"\nGiao nhau giữa 10 láng giềng theo text và theo ảnh: {overlap:.1%} (hai nguồn nhìn sản phẩm theo hai cách khác nhau)")
(RESULTS / "analysis_m1_embedding_semantics.json").write_text(json.dumps(m1, ensure_ascii=False, indent=2), encoding="utf-8")
'''

M2 = r'''
# M2 - giải phẫu tower đã huấn luyện (multimodal): mỗi nguồn chiếm bao nhiêu trong vector sản phẩm (trước khi chuẩn hoá)?
ck = torch.load(CKPT, map_location="cpu", weights_only=False)
model = Tower().to(device)
model.load_state_dict(ck["state"])
model.set_degree(ck["degree"], ck.get("cold_min_degree", 0))
model.eval()
DEG = np.asarray(ck["degree"])
SERVING = ck["serving"]
print("checkpoint:", CKPT.name, "| modality:", ck.get("modality"), "| best_epoch:", ck.get("best_epoch"), "| luật phục vụ:", SERVING)

@torch.no_grad()
def components(m):
    id_v = torch.sigmoid(m.id_gate) * m.id.weight * m.id_keep
    txt_v = m.text_proj(m.text)
    img_v = torch.sigmoid(m.image_gate) * m.image_proj(m.image)
    return id_v, txt_v, img_v

id_v, txt_v, img_v = components(model)
norm = lambda x: x.norm(dim=1).numpy()
n_id, n_txt, n_img = norm(id_v), norm(txt_v), norm(img_v)
tot = n_id ** 2 + n_txt ** 2 + n_img ** 2 + 1e-12
cos = lambda a, b: float(torch.nn.functional.cosine_similarity(a, b, dim=1)[1:].mean())
m2 = {"gate_id": float(torch.sigmoid(model.id_gate)), "gate_image": float(torch.sigmoid(model.image_gate)),
      "cos_text_image": cos(txt_v, img_v), "cos_text_id": cos(txt_v, id_v), "cos_image_id": cos(img_v, id_v), "groups": {}}
for label, mask in (("sản phẩm đã bán (degree>0)", DEG > 0), ("sản phẩm chưa bán trong tập huấn luyện (degree=0)", DEG == 0)):
    mask = mask.copy(); mask[0] = False
    m2["groups"][label] = {"items": int(mask.sum()), "id": float(n_id[mask].mean()), "text": float(n_txt[mask].mean()), "image": float(n_img[mask].mean()),
                           "share_sq_id": float((n_id[mask] ** 2 / tot[mask]).mean()), "share_sq_text": float((n_txt[mask] ** 2 / tot[mask]).mean()), "share_sq_image": float((n_img[mask] ** 2 / tot[mask]).mean())}
print(f"cổng: ID = sigmoid(id_gate) = {m2['gate_id']:.3f} (khởi tạo 0,119) | ảnh = sigmoid(image_gate) = {m2['gate_image']:.3f} (khởi tạo 0,5)")
print(f"cosine trung bình trong không gian tower: text–ảnh {m2['cos_text_image']:+.3f} | text–ID {m2['cos_text_id']:+.3f} | ảnh–ID {m2['cos_image_id']:+.3f}")
print(f"\n{'nhóm sản phẩm':<52}{'số':>8}{'‖ID‖':>8}{'‖text‖':>8}{'‖ảnh‖':>8}   % bình phương độ lớn: ID / text / ảnh")
for label, g in m2["groups"].items():
    print(f"{label:<52}{g['items']:>8,}{g['id']:>8.3f}{g['text']:>8.3f}{g['image']:>8.3f}   {g['share_sq_id']:.1%} / {g['share_sq_text']:.1%} / {g['share_sq_image']:.1%}")
(RESULTS / "analysis_m2_tower_anatomy.json").write_text(json.dumps(m2, ensure_ascii=False, indent=2), encoding="utf-8")
'''

M3 = r'''
# M3 - tắt từng nguồn LÚC SUY LUẬN trong tower đã huấn luyện (không huấn luyện lại), đo lại trên test với đúng quy trình của E8 (tower refit + luật phục vụ)
import torch.nn.functional as F

test_context = {user: train.get(user, []) + selection_window.get(user, []) + valid.get(user, []) for user in test}
popular_refit = [int(i) for i in np.argsort(-DEG, kind="stable") if i != 0]
serving = make_serving("test", SERVING["active_days"], SERVING["cold_bonus"], SERVING["pop_weight"])
warm = lambda _, item: DEG[item] > 0
cold = lambda _, item: DEG[item] == 0

@torch.no_grad()
def evaluate_table(table):
    model.item_table = lambda id_drop=0.0, t=table: t
    rankings, fallback = rank_users(model, test_context, list(test), popular_refit, serving=serving)
    return {"overall": full_ranking_metrics(rankings, test, fallback=fallback), "warm": full_ranking_metrics(rankings, test, target_filter=warm),
            "strict_cold": full_ranking_metrics(rankings, test, target_filter=cold)}

VARIANTS = {"đủ ID + text + ảnh": (1, 1, 1), "bỏ ID": (0, 1, 1), "bỏ text": (1, 0, 1), "bỏ ảnh": (1, 1, 0),
            "chỉ ID": (1, 0, 0), "chỉ text": (0, 1, 0), "chỉ ảnh": (0, 0, 1)}
m3, t0 = {}, time.time()
for label, (u_id, u_txt, u_img) in VARIANTS.items():
    v = u_id * id_v + u_txt * txt_v + u_img * img_v
    m3[label] = evaluate_table(F.normalize(v, dim=1))
    print(f"{label:<20} xong ({time.time() - t0:.0f}s)", flush=True)
# ID chỉ cho sản phẩm ĐÃ BÁN: sản phẩm chưa từng xuất hiện trong tập huấn luyện có ID là giá trị khởi tạo ngẫu nhiên (không nhận gradient dương)
warm_only = torch.tensor((DEG > 0).astype("float32"))[:, None]
label = "ID chỉ cho SP đã bán + text + ảnh"
m3[label] = evaluate_table(F.normalize(id_v * warm_only + txt_v + img_v, dim=1))
print(f"{label:<20} xong ({time.time() - t0:.0f}s)", flush=True)

print(f"\nTest (tower refit, luật phục vụ như E8). Hit@12 / Recall@100 / NDCG@12; số khách: overall {m3['đủ ID + text + ảnh']['overall']['evaluated_users']}")
print(f"{'':<20}{'overall Hit@12':>15}{'Rec@100':>9}{'NDCG@12':>9}{'warm Hit@12':>13}{'cold Hit@100':>14}")
base = m3["đủ ID + text + ảnh"]["overall"]["HitRate@12"]
for label, r in m3.items():
    o = r["overall"]
    print(f"{label:<20}{o['HitRate@12']:>15.4f}{o['Recall@100']:>9.4f}{o['NDCG@12']:>9.4f}{r['warm']['HitRate@12']:>13.4f}{r['strict_cold']['HitRate@100']:>14.4f}   ({o['HitRate@12'] / base - 1:+.0%} so với đủ)")
(RESULTS / "analysis_m3_knockout.json").write_text(json.dumps(m3, ensure_ascii=False, indent=2), encoding="utf-8")
'''


M3B = r'''
# M3b - cùng các biến thể "tắt nguồn" nhưng chấm theo negative sampling 1+99 (nb02: mỗi cặp (khách, item thật) + 99 item ngẫu nhiên, hạng của item thật trong 100).
# Chỉ dùng điểm tower thuần (không luật phục vụ, giống "tower thuần" ở E13). Chạy trên MỘT NỬA số khách test (chọn ngẫu nhiên, seed cố định) cho nhẹ máy;
# mọi biến thể dùng đúng cùng các negative nên so sánh ghép cặp được.
half = sorted(test)
sub_rng = np.random.default_rng(0)
half = [half[i] for i in sorted(sub_rng.choice(len(half), len(half) // 2, replace=False))]
test_half = {u: test[u] for u in half}
SAMPLED_SLICES = {"overall": None, "warm": lambda u, i: DEG[i] > 0, "cold": lambda u, i: DEG[i] == 0}
tables = {label: u_id * id_v + u_txt * txt_v + u_img * img_v for label, (u_id, u_txt, u_img) in VARIANTS.items()}
tables["ID chỉ cho SP đã bán + text + ảnh"] = id_v * warm_only + txt_v + img_v
m3b, t0 = {}, time.time()
for label, v in tables.items():
    table = F.normalize(v, dim=1)
    model.item_table = lambda id_drop=0.0, t=table: t
    m3b[label] = {}
    for strategy in ("uniform", "popularity"):
        for slice_name, flt in SAMPLED_SLICES.items():
            r = sampled_eval(tower_score_fn(model, test_context), test_context, test_half, strategy=strategy, neg_weights=DEG, target_filter=flt)
            m3b[label][f"{strategy}/{slice_name}"] = {k: r[k] for k in ("n_pairs", "HitRate@10", "HitRate@10_ci95", "HitRate@20", "NDCG@10", "MRR")}
    print(f"{label:<36} xong ({time.time() - t0:.0f}s)", flush=True)

print(f"\nNegative sampling 1+99, {len(test_half)} khách test (một nửa). HitRate@10 ± CI95 (ngẫu nhiên = 0,100):")
print(f"{'':<36}{'uniform: tổng':>16}{'warm':>8}{'cold':>8}   {'popularity: tổng':>17}{'warm':>8}{'cold':>8}")
for label, r in m3b.items():
    cells = [f"{r[f'{st}/{sl}']['HitRate@10']:.3f}" for st in ("uniform", "popularity") for sl in ("overall", "warm", "cold")]
    ci_u, ci_p = r["uniform/overall"]["HitRate@10_ci95"], r["popularity/overall"]["HitRate@10_ci95"]
    print(f"{label:<36}{cells[0] + ' ±' + format(ci_u, '.3f'):>16}{cells[1]:>8}{cells[2]:>8}   {cells[3] + ' ±' + format(ci_p, '.3f'):>17}{cells[4]:>8}{cells[5]:>8}")
(RESULTS / "analysis_m3b_knockout_sampled.json").write_text(json.dumps(m3b, ensure_ascii=False, indent=2), encoding="utf-8")
'''

M5 = r'''
# M5 - cold-start THẬT SỰ: xếp hạng riêng trong nhóm sản phẩm chưa có giao dịch nào trước tuần test (logic của scripts/probe_cold_clip.py, E9).
# Hồ sơ khách = trung bình embedding 10 sản phẩm gần nhất; điểm = cosine với từng sản phẩm cold. Hit@K tính TRONG nhóm cold.
import numpy as np

cut = int(ev["test"]["t_dat"].cast(pl.Int32).min())
all_events = pl.concat([ev[n].select("idx", "t_dat") for n in ev])
a_idx, a_day = all_events["idx"].to_numpy(), all_events["t_dat"].cast(pl.Int32).to_numpy()
first = np.full(N_ITEMS + 1, 10 ** 9); np.minimum.at(first, a_idx, a_day)
pool = np.where(first[1:] >= cut)[0] + 1
poolset = set(pool.tolist())
history = {u: train.get(u, []) + selection_window.get(u, []) + valid.get(u, []) for u in test}
targets = {}
for u, items_bought in test.items():
    got = {i for i in items_bought if i in poolset}
    if got and history.get(u):
        targets[u] = got
users = list(targets)
pos = [set(np.where(np.isin(pool, list(targets[u])))[0].tolist()) for u in users]
print(f"nhóm cold: {len(pool):,} sản phẩm | khách có mua sản phẩm cold ở tuần test: {len(users)} | random Hit@100 ≈ {100 / len(pool):.4f} × số mục tiêu/khách")

def hit_vec(score, k):
    top = np.argpartition(-score, k, axis=1)[:, :k]
    return np.array([float(len(set(top[i].tolist()) & pos[i]) > 0) for i in range(len(users))])

def paired(a, b, n_boot=2000, seed=0):
    diff, rng = a - b, np.random.default_rng(seed)
    boots = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(n_boot)])
    return float(diff.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))

m5 = {"pool": int(len(pool)), "users": len(users), "variants": {}, "paired": {}}
per_user = {}
for name, matrix in EMB.items():
    P = matrix[pool - 1]
    U = np.stack([nz(matrix[np.asarray(history[u][-10:]) - 1].mean(0, keepdims=True))[0] for u in users])
    sim = U @ P.T
    per_user[name] = {k: hit_vec(sim, k) for k in (100, 500)}
    m5["variants"][name] = {f"hit@{k}": float(per_user[name][k].mean()) for k in (100, 500)}
for a_, b_ in (("image", "text"), ("image", "text+image"), ("text+image", "text")):
    m5["paired"][f"{a_} - {b_}"] = {f"hit@{k}": dict(zip(("mean", "lo", "hi"), paired(per_user[a_][k], per_user[b_][k]))) for k in (100, 500)}
rand = {k: float(np.mean([1 - math.comb(len(pool) - len(p), k) / math.comb(len(pool), k) if len(p) else 0 for p in pos])) for k in (100,)}
m5["random_hit@100"] = rand[100]
print(f"\n{'embedding dùng cho hồ sơ + sản phẩm':<38}{'Hit@100 trong nhóm cold':>26}{'Hit@500':>10}")
print(f"{'ngẫu nhiên':<38}{rand[100]:>26.4f}")
for name, r in m5["variants"].items():
    print(f"{name:<38}{r['hit@100']:>26.4f}{r['hit@500']:>10.4f}")
print("\nChênh lệch ghép cặp theo khách (CI95 bootstrap):")
for pair, d in m5["paired"].items():
    print(f"  {pair:<24} Hit@100 {d['hit@100']['mean']:+.4f} [{d['hit@100']['lo']:+.4f}, {d['hit@100']['hi']:+.4f}] | Hit@500 {d['hit@500']['mean']:+.4f} [{d['hit@500']['lo']:+.4f}, {d['hit@500']['hi']:+.4f}]")
(RESULTS / "analysis_m5_cold_start.json").write_text(json.dumps(m5, ensure_ascii=False, indent=2), encoding="utf-8")
'''

M4 = r'''
# M4 - huấn luyện lại tower từ đầu với từng nguồn (notebook 02, cùng dữ liệu/seed/cấu hình). Kết quả: docs/results/modality/<modality>/retrieval_metrics.json
ORDER = ["id", "text", "image", "multimodal"]
LABEL = {"id": "chỉ ID", "text": "chỉ text", "image": "chỉ ảnh", "multimodal": "ID + text + ảnh"}
runs = {m: json.loads((RESULTS / m / "retrieval_metrics.json").read_text(encoding="utf-8")) for m in ORDER if (RESULTS / m / "retrieval_metrics.json").is_file()}
print("đã có:", list(runs))
m4 = {"modalities": {}}
def fr(run, part, sl, key):
    return run[part]["full_ranking"][sl][key]

print("\nTEST (tower refit + luật phục vụ chọn trên valid) - full-ranking trên 105.542 sản phẩm")
print(f"{'':<16}{'Hit@12':>8}{'Hit@100':>9}{'Rec@100':>9}{'NDCG@12':>9} |{'warm H@12':>10}{'cold H@100':>11}{'lặp lại H@12':>13}{'khám phá H@12':>14} | epoch  luật phục vụ")
for m, run in runs.items():
    o = run["test"]["full_ranking"]["overall"]
    row = {"overall": {k: o[k] for k in ("HitRate@12", "HitRate@100", "Recall@100", "NDCG@12")},
           "warm_hit12": fr(run, "test", "warm_items", "HitRate@12"), "cold_hit100": fr(run, "test", "strict_cold_items", "HitRate@100"),
           "repeat_hit12": fr(run, "test", "repeat_items", "HitRate@12"), "explore_hit12": fr(run, "test", "explore_items", "HitRate@12"),
           "best_epoch": run["config"]["best_epoch"], "serving_rule": run["serving_rule"],
           "sampled_uniform_hr10": {s: run["test"]["sampled_1plus99"][f"uniform/{s}"]["tower"]["HitRate@10"] for s in ("overall", "warm_items", "strict_cold_items")},
           "valid_overall": {k: run["valid"]["full_ranking"]["overall"][k] for k in ("HitRate@12", "HitRate@100", "Recall@100")}}
    m4["modalities"][m] = row
    sr = run["serving_rule"]
    print(f"{LABEL[m]:<16}{o['HitRate@12']:>8.4f}{o['HitRate@100']:>9.4f}{o['Recall@100']:>9.4f}{o['NDCG@12']:>9.4f} |{row['warm_hit12']:>10.4f}{row['cold_hit100']:>11.4f}{row['repeat_hit12']:>13.4f}{row['explore_hit12']:>14.4f} | {row['best_epoch']:>5}  D={sr['active_days']} b={sr['cold_bonus']} w={sr['pop_weight']}")
if runs:
    base = runs.get("multimodal")
    print("\nSampled 1+99 (negative uniform), HitRate@10 của tower:")
    print(f"{'':<16}{'overall':>9}{'warm':>9}{'cold':>9}")
    for m in runs:
        s = m4["modalities"][m]["sampled_uniform_hr10"]
        print(f"{LABEL[m]:<16}{s['overall']:>9.3f}{s['warm_items']:>9.3f}{s['strict_cold_items']:>9.3f}")
    if base:
        print("\nTương đối so với ID + text + ảnh (test, full-ranking Hit@12 / Hit@100 / Recall@100):")
        for m, run in runs.items():
            o, b = run["test"]["full_ranking"]["overall"], base["test"]["full_ranking"]["overall"]
            print(f"{LABEL[m]:<16}{o['HitRate@12'] / b['HitRate@12'] - 1:>+9.0%}{o['HitRate@100'] / b['HitRate@100'] - 1:>+9.0%}{o['Recall@100'] / b['Recall@100'] - 1:>+9.0%}")
(RESULTS / "analysis_m4_retrain_ablation.json").write_text(json.dumps(m4, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
'''


def main() -> None:
    cells = [
        ("md", INTRO), ("code", SETUP),
        ("md", "## M1 — Embedding text và embedding ảnh mã hóa điều gì?\nVới 10.000 sản phẩm ngẫu nhiên, 10 láng giềng gần nhất theo embedding có cùng thuộc tính bao nhiêu %. Cột \"ngẫu nhiên\" là tỉ lệ nếu chọn láng giềng bừa."), ("code", M1),
        ("md", "## M2 — Giải phẫu tower đã huấn luyện\nVector sản phẩm = `sigmoid(id_gate)·ID + text_proj(text) + sigmoid(image_gate)·image_proj(ảnh)`, rồi chuẩn hoá. Đo độ lớn từng thành phần: thành phần lớn hơn chi phối hướng của vector."), ("code", M2),
        ("md", "## M3 — Tắt từng nguồn lúc suy luận\nChỉ đo mức phụ thuộc (không huấn luyện lại): tower đã học cùng lúc cả ba nguồn, nên tắt một nguồn làm các nguồn còn lại bị lệch khỏi chỗ đã thích nghi. Bằng chứng nhân quả là M4."), ("code", M3),
        ("md", "## M3b — Cùng phép tắt từng nguồn nhưng chấm theo negative sampling 1+99\nMỗi cặp (khách, sản phẩm khách thật sự mua) được xếp cùng 99 sản phẩm ngẫu nhiên; đo sản phẩm thật nằm trong top 10 bao nhiêu %. Hai kiểu negative: `uniform` (đều trên catalog) và `popularity` (theo độ phổ biến, khó hơn). Ngẫu nhiên = 0,100. Chạy trên một nửa số khách test."), ("code", M3B),
        ("md", "## M5 — Cold-start thật sự: text hay ảnh?\nChỉ xét sản phẩm chưa có giao dịch nào trước tuần test. Không dùng tower: chỉ độ giống embedding giữa hồ sơ khách và sản phẩm."), ("code", M5),
        ("md", "## M4 — Huấn luyện lại tower với từng nguồn (CHƯA THỰC HIỆN, ngoài kết quả cuối)\nCell này chỉ đọc kết quả nếu đã chạy. Nội dung dự kiến: của `scripts/run_modality_ablation.py` (notebook 02 chạy 4 lần với `HM_MODALITY` khác nhau, mỗi lần huấn luyện từ đầu, quét luật phục vụ trên valid, refit trước khi chấm test). **Một seed mỗi nguồn**: nhiễu chọn epoch cỡ ±0,003 Recall@100 (E8), nên chênh lệch nhỏ hơn mức này không kết luận được."), ("code", M4),
    ]
    path = lab.NOTEBOOKS / "11_hm_modality_analysis.ipynb"
    notebook = lab.to_notebook("11_hm_modality_analysis", cells, lab.metric_functions())
    kept = lab.keep_outputs(notebook, path)
    path.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote 11_hm_modality_analysis", f"(giữ output của {kept} cell không đổi)" if kept else "")


if __name__ == "__main__":
    main()
