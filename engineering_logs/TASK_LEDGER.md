# Task ledger

| Task | Status | Evidence |
|---|---|---|
| 20260922-1120-hm-kaggle-notebooks | Complete | Generated H&M Kaggle notebook sequence; notebook code compiles. |
| 20261005-hm-coldstart-eval-v2 | Complete (experiments) | Notebooks 00/02/03 v2 run on Kaggle (4 runs); results in `docs/hm/results/`; report `docs/hm/03_experiments_and_results.md`. |
| 20261005-docs-sync-hm | Complete | `docs/hm/` created; stale H&M docs replaced/removed; scope notes on Amazon docs; indexes, README, ROADMAP, AGENT.md, engineering logs updated. |
| hm-modality-ablation | Partial | Inference-time knock-out + embedding/cold-start analysis done (`hm/docs/03_experiments_and_results.md` E16, notebook 11). Retraining one tower per `HM_MODALITY=id/text/image` NOT done (`hm/scripts/run_modality_ablation.py` ready). |
| hm-port-inference-to-src | Open | Inference logic still lives only in notebooks. |
| thesis-rewrite-hm | Open | `docs/LuanVan/` still written for Amazon; mapping in `docs/hm/05_thesis_plan.md`, section 7. |
