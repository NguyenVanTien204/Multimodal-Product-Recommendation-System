"""Feature ablation of the H&M LightGBM reranker, outside the notebook.

The logic lives in notebook 03 (cell tagged `# ablation-cell`: `run_feature_ablation`), so notebook and script cannot
drift apart. This script executes the notebook's code cells up to the metric helpers plus the ablation cell, builds the
three candidate windows (without the sampled 1+99 sets, which are not needed), and calls the notebook function.

    HM_DATA_DIR=<data/hm> HM_RETRIEVAL_DIR=<dir with best_retrieval.pt + best_retrieval_refit.pt> \
        python scripts/ablate_reranker_features.py --seeds 3 --out docs/results/reranker_ablation.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "03_hm_reranking_evaluation.ipynb"
LAST_SHARED_CELL = 16   # metric helpers; cells 17+ train the two fixed variants
SKIP_CELLS = {12}       # builds the sampled 1+99 sets too; we build the groups ourselves


def load_notebook_namespace() -> dict:
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    ns: dict = {"__name__": "__ablation__"}
    for i, cell in enumerate(cells):
        source = "".join(cell["source"])
        if cell["cell_type"] != "code" or i in SKIP_CELLS or not (i <= LAST_SHARED_CELL or "# ablation-cell" in source):
            continue
        exec(compile(source, f"<nb03 cell {i}>", "exec"), ns)
    return ns


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--out", default="docs/results/reranker_ablation.json")
    parser.add_argument("--only", default="", help="comma-separated variant names (default: all)")
    args = parser.parse_args()

    t0 = time.time()
    ns = load_notebook_namespace()
    build_window, towers = ns["build_window"], ns["towers"]
    train, selection, valid, test = ns["train"], ns["selection"], ns["valid"], ns["test"]
    train_groups, _ = build_window("selection", train, selection, towers["base"])
    valid_groups, _ = build_window("valid", {u: train.get(u, []) + selection.get(u, []) for u in valid}, valid, towers["base"])
    test_groups, _ = build_window("test", {u: train.get(u, []) + selection.get(u, []) + valid.get(u, []) for u in test}, test, towers["refit"])
    print(f"groups built in {time.time() - t0:.0f}s | test candidates:", {k: round(v, 4) for k, v in ns["candidate_metrics"](test_groups).items()}, flush=True)

    results = ns["run_feature_ablation"](train_groups, valid_groups, test_groups, seeds=args.seeds, threads=args.threads,
                                         only=set(args.only.split(",")) if args.only else None)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
    ns["print_ablation"](results)
    print(f"done in {time.time() - t0:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()
