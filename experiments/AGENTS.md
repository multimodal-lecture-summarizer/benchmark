# AGENTS.md — benchmark/experiments

Everything that produces benchmark evidence. Read `../AGENTS.md` for the research rules first.

| Path | Contents |
|---|---|
| `notebooks/` | Colab notebooks (mostly Tesla T4 or L4), named `<task>-<what>-colab[-t4]-<YYMMDD>-v<N>.ipynb`. `results/` holds executed copies with outputs; `diagnostics/` holds EDA notebooks. |
| `notebooks/notebook_manifest.yaml` | Inventory of executed EDA, pilot and evaluation notebooks. `notebooks: []` with `manifest_status: on_demand` means no run is queued; add an entry only for a concrete run. |
| `scripts/` | Builders (`build_*_notebook.py`), runners, scorers, bundle/packaging, audit and bootstrap code (`paired_bootstrap.py`, `tracking_scoring.py`, ...). |
| `registry/` | Frozen contracts: `candidates.yaml`, `metric_registry.yaml`, `research_decisions.yaml`, `protocols/<protocol-id>/` (protocol, scorer spec, decision rules), `datasets/` (cohorts, selected IDs, GT policy, freeze receipts), `models/`, `results/`. `contract_validator.py` checks them. |
| `results/` | Small audited result sets committed to git (for example `cvid-spotting-t4-r5-261016/`: `metrics.csv`, `audit.json`, artifact manifest). |
| `evaluation/` | ASR adapters, worker and metric code used by the ASR architecture run. |
| `pipeline/` | Orchestrator, quality gates and sprint code from the early app-integration phase. |
| `dashboards/` | Static HTML leaderboards from RQ1. Historical. |
| `datasets/` | Local corpora, ignored by git except `eduviqa/*.json`. |
| `outputs/` | Generated run outputs, ignored by git. |
| `legacy_notebooks/`, `legacy_visual/`, `notebook_history_*.zip` | Archived material. Read only. |

## Working rules

- **Notebooks are generated.** When a `build_*_notebook.py` exists for a notebook, edit the builder and regenerate; do not hand-edit the `.ipynb`. Tests in `../tests/test_*_notebook.py` check the generated cells.
- Never overwrite an executed notebook in `notebooks/results/` or a file under `registry/protocols/`, `registry/datasets/` or `results/`. New runs get new versioned IDs (`...-261129-v1`).
- A protocol is frozen before the test split is scored: cohort IDs, metric, scorer settings, decision thresholds and seeds are written to the registry and hashed first.
- Large inputs (videos, model weights, full prediction exports, evidence ZIPs) stay on Google Drive or in `../research-data/`. Commit only the small, hash-bound summaries.
- Do not run notebooks or model inference locally; they target Colab. Local work is building, packaging, scoring stored outputs and tests.
