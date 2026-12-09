"""Ablation modality của User Tower: chạy notebook 02 (không sửa) với HM_MODALITY = multimodal | text | image | id, mỗi lần một tiến trình riêng.

Cùng dữ liệu, cùng seed, cùng cấu hình mặc định (ID-dropout 0,3, cold-fix, luật phục vụ quét trên valid, refit) - chỉ đổi cách dựng vector item:
    id         : chỉ embedding ID học được
    text       : chỉ text_proj(Jina text)
    image      : chỉ image_proj(Jina ảnh)
    multimodal : ID (cổng sigmoid) + text + sigmoid(cổng ảnh) * ảnh
Checkpoint lớn (~490 MB/bản) ghi vào <runs>/<modality>/ (ngoài git); file kết quả nhỏ được chép sang docs/results/modality/<modality>/.

    python scripts/run_modality_ablation.py --data data/hm --runs data/hm/modality_runs [--modalities text image id] [--quick]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "02_hm_retrieval.ipynb"
RESULT_FILES = ("retrieval_metrics.json", "retrieval_history.json")

EXEC = r"""
import json, sys
cells = json.load(open(sys.argv[1], encoding='utf-8'))['cells']
ns = {'__name__': '__main__'}
for i, c in enumerate(cells):
    if c['cell_type'] == 'code':
        print(f'##### cell {i}', flush=True)
        exec(compile(''.join(c['source']), f'<nb02 cell {i}>', 'exec'), ns)
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(ROOT / "data" / "hm"))
    parser.add_argument("--runs", default=str(ROOT / "data" / "hm" / "modality_runs"))
    parser.add_argument("--results", default=str(ROOT / "docs" / "results" / "modality"))
    parser.add_argument("--modalities", nargs="+", default=["multimodal", "text", "image", "id"])
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--quick", action="store_true", help="smoke test: 2000 khách, 1 epoch (kết quả không dùng)")
    args = parser.parse_args()

    for modality in args.modalities:
        out = Path(args.runs) / modality / ("quick" if args.quick else "")
        results = Path(args.results) / modality / ("quick" if args.quick else "")
        if (results / "retrieval_metrics.json").is_file():
            print(f"[{modality}] đã có kết quả ở {results}, bỏ qua")
            continue
        out.mkdir(parents=True, exist_ok=True)
        results.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, "HM_MODALITY": modality, "HM_DATA_DIR": args.data, "HM_OUTPUT_DIR": str(out), "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
        if args.quick:
            env.update({"HM_DEBUG_USERS": "2000", "HM_EPOCHS": "1"})
        log = out / "run.log"
        t0 = time.time()
        print(f"[{modality}] bắt đầu -> {log}", flush=True)
        with log.open("w", encoding="utf-8") as handle:
            code = subprocess.run([args.python, "-u", "-c", EXEC, str(NOTEBOOK)], env=env, stdout=handle, stderr=subprocess.STDOUT).returncode
        print(f"[{modality}] xong trong {time.time() - t0:.0f}s (exit {code})", flush=True)
        if code != 0:
            print("".join(log.read_text(encoding="utf-8").splitlines(keepends=True)[-25:]))
            raise SystemExit(f"{modality} thất bại, xem {log}")
        for name in RESULT_FILES:
            if (out / name).is_file():
                shutil.copy(out / name, results / name)
        meta = json.loads((out / "retrieval_metrics.json").read_text(encoding="utf-8"))
        (results / "run_info.json").write_text(json.dumps({"modality": modality, "seconds": round(time.time() - t0), "quick": args.quick,
                                                           "serving_rule": meta.get("serving_rule"), "config": meta.get("config")}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
