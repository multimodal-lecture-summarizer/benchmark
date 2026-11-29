# AGENTS.md — benchmark research repo

Research workspace that selects and evaluates the models used by the app in the sibling repo `../multimodal-lecture-summarizer/`. Work runs on Colab notebooks; this repo keeps the code that builds them, the frozen protocols and registry entries, and the audited results. See also `../AGENTS.md`.

Read first: `README.md` (dated status log, newest first), `docs/README.md` (documentation index), `docs/BENCHMARK.md` (protocol, metrics, results and limits per task), `docs/DATASET_EDA.md`.

## Scope (user decision 2026-11-03)

English university lectures and academic conference talks with one main speaker and text-bearing slides. Tasks: ASR, slide OCR, slide transitions, summarization, retrieval/QA. Detection 03a and tracking 03b are historical evidence; the app still runs tracking (on by default since 2026-11-29), but new tracking work is out of scope unless the user asks.

## Layout

| Path | Contents |
|---|---|
| `experiments/` | Notebooks, the scripts that build and score them, registry and results. Has its own `AGENTS.md`. |
| `tests/` | Pytest suite (~180 files) for scripts, scorers, notebook builders and protocol checks. Imports `experiments.*` and `benchmarks.*` from the repo root. |
| `benchmarks/` | Early benchmark framework: `models/` (chaptering, summarization, retrieval QA), `metrics/`, `scripts/run_*_benchmark.py`. Historical; current runs go through `experiments/`. |
| `docs/` | Protocol and EDA docs, `results/` notes per run, `archive/` (historical), `frozen_decisions.json` (original design, partly superseded). |
| `plans/` | Repo-local plans (master plan `plans/260901-unified-scientific-benchmark/framework/00-master-plan.md`, RQ2 plan). Most decision and audit reports live in the workspace `../plans/reports/`, linked as `../plans/reports/...`. |
| `reports/` | Older JSON result summaries (RQ0, RQ3, EDA audit). |
| `research-notes/` | Zipped snapshots of workspace docs and plans. Do not edit. |
| `research-data/` | Local only, not tracked: downloaded datasets, pytest scratch dirs, OCR venv. Never commit or bulk-delete. |
| `tools/` | Small utilities (`extract_docx.py`, draw.io tree generator). |
| `benchmark/` | Stray nested folder, not tracked. Ignore. |

## Commands

```powershell
cd benchmark
python -m pytest tests -q                      # full suite
python -m pytest tests/test_tracking_scoring.py -q
```

Some tests skip when optional packages (for example `trackeval`) are missing. Do not run model inference locally; GPU and model work goes into a Colab notebook.

## Research rules

- Each task goes through: verified dataset and candidates → executed EDA notebook → frozen cohort, metric and decision rule → evaluation notebook on the same units. Rules are frozen (SHA-256 bound in `experiments/registry/`) **before** any score is seen.
- Never edit a frozen protocol, cohort, scorer spec or result file. Supersede it with a new versioned artifact and record why.
- `no_selection` and `no_difference` are valid outcomes. Keep failed items in the denominator; do not rerun to improve a number.
- Separate confirmed results from diagnostic or post-hoc ones and say which applies. Do not treat a plan, runner, registry entry or unexecuted notebook as a result.
- Every reported number must trace to a stored artifact (CSV, JSON, executed notebook). Recompute from that artifact instead of copying from prose.
- No human scoring in the TIB summarization benchmark (user decision); faithfulness checks such as MiniCheck are post-hoc signals.
- When a result changes what the app should run, update `docs/BENCHMARK.md`, the README status log, and tell the user so the app config, Miro board and slides can follow.
- Commits: `feat(benchmark)`, `fix(benchmark)`, `docs(benchmark)`, `feat(tib)`, ... without AI references.
