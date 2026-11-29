"""Build the tib-summ-v2 claim-scoring notebook and its code bundle (nothing is executed).

    python -m experiments.scripts.build_tib_summ_v2_scoring_notebook

The notebook scores claim sentences with MiniCheck and AlignScore-large against full dev/test sources. Phase 4
runs it on controls.jsonl; later phases point it at candidate summary sentences (same input contract).
"""
from __future__ import annotations

import textwrap
import zipfile
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "experiments/notebooks/tib-summ-v2-scoring-colab-t4.ipynb"
BUNDLE = ROOT / "research-data/tib-summ-v2/tib-summ-v2-scoring-code.zip"
BUNDLE_FILES = [
    "experiments/__init__.py",
    "experiments/scripts/__init__.py",
    "experiments/scripts/tib_summ_v2_scoring.py",
    "experiments/scripts/tib_summ_v2_controls.py",
    "experiments/scripts/tib_summ_v2_scorer_gate.py",
    "experiments/scripts/tib_summary_constructors.py",
    "experiments/scripts/tib_benchmark_output.py",
    "experiments/registry/protocols/tib-summ-v2/protocol.json",
]


def code(source: str):
    return nbformat.v4.new_code_cell(textwrap.dedent(source).strip("\n"))


def md(source: str):
    return nbformat.v4.new_markdown_cell(textwrap.dedent(source).strip("\n"))


def build_notebook() -> nbformat.NotebookNode:
    cells = [
        md('''
            # tib-summ-v2: claim scoring on Colab T4 (MiniCheck + AlignScore-large)

            Scores one claim sentence at a time against the full source, with both protocol scorers
            (`minicheck_roberta_large`, `alignscore_large`). Phase 4 runs it on `controls.jsonl` to validate the
            scorers; later phases reuse it on candidate summary sentences. Set `JOB` in the first code cell:
            `"dev_claims"` (default, candidate sentences) or `"controls"` (scorer validation).

            **Choose a T4 GPU runtime.** Private inputs in Drive `MyDrive/TIB_SUMM_V2/` (TIB source use is
            local/private/noncommercial): the code bundle `tib-summ-v2-scoring-code.zip`, `canonical_records.jsonl.gz`
            and the job's input (`dev_claims.jsonl`, made on the PC by `tib_summ_v2_score_rows claims`, or `controls.jsonl`).
            Candidate sentences are scored in the protocol's `scoring_precision` (fp16, shown equivalent to the fp32
            validation on a 300-control sample). Every score is appended to Drive as it is computed, so a disconnected
            session resumes by running the notebook again. A scorer that cannot be installed is reported and stops the
            run for that scorer; nothing replaces it (a scorer change is a protocol decision).
        '''),
        code('''
            import hashlib, json, platform, subprocess, sys, time, zipfile
            from pathlib import Path

            def say(step, ok, message):
                """One clearly marked status line per cell: [step] OK/FAIL message."""
                print(f"\\n===== [{step}] {'OK  ' if ok else 'FAIL'} {message}")

            JOB = "dev_claims"        # "dev_claims" (candidate sentences) | "controls" (scorer validation)
            INPUT_NAME, OUTPUT_NAME, ID_FIELD = {
                "dev_claims": ("dev_claims.jsonl", "dev_claim_scores.jsonl", "item_id"),
                "test_claims": ("test_claims.jsonl", "test_claim_scores.jsonl", "item_id"),
                "controls": ("controls.jsonl", "control_scores.jsonl", "control_id"),
            }[JOB]
            PRECISION = "fp16"        # the protocol's scoring_precision; checked below
            PRECISION_CHECK = False   # True (JOB = "controls"): rescore a 300-control sample in fp16 against control_scores.jsonl
            CHECK_PER_KIND = 50
            if PRECISION_CHECK:
                assert JOB == "controls", "the precision check runs on the controls"
                PRECISION, REFERENCE_NAME, OUTPUT_NAME = "fp16", "control_scores.jsonl", "control_scores_fp16_check.jsonl"
            elif JOB == "controls" and PRECISION != "fp32":  # keep the fp32 reference file free of other precisions
                OUTPUT_NAME = OUTPUT_NAME.replace(".jsonl", f"_{PRECISION}.jsonl")
            IN_COLAB = "google.colab" in sys.modules
            if IN_COLAB:
                from google.colab import drive
                drive.mount("/content/drive")
                DRIVE_DIR = Path("/content/drive/MyDrive/TIB_SUMM_V2")
                ROOT = Path("/content/summ_v2"); ROOT.mkdir(exist_ok=True)
                with zipfile.ZipFile(DRIVE_DIR / "tib-summ-v2-scoring-code.zip") as bundle:
                    bundle.extractall(ROOT)
                RECORDS_PATH, DATA_DIR = DRIVE_DIR / "canonical_records.jsonl.gz", DRIVE_DIR
            else:
                here = Path.cwd()
                ROOT = next(p for p in [here, *here.parents] if (p / "experiments/scripts/tib_summ_v2_scoring.py").exists())
                RECORDS_PATH = ROOT / "research-data/tib-qualification-261019-1703/eda/canonical_records.jsonl.gz"
                DATA_DIR = ROOT / "research-data/tib-summ-v2"
            sys.path.insert(0, str(ROOT))
            INPUT_PATH, OUT_PATH = DATA_DIR / INPUT_NAME, DATA_DIR / OUTPUT_NAME
            for path in (RECORDS_PATH, INPUT_PATH):
                assert path.exists(), f"Missing input: {path}"
            PROTOCOL = json.loads((ROOT / "experiments/registry/protocols/tib-summ-v2/protocol.json").read_text(encoding="utf-8"))
            if JOB != "controls":  # candidate scores must use the precision the protocol declares
                assert PRECISION == PROTOCOL["scoring_precision"], (
                    f"candidate sentences are scored in {PROTOCOL['scoring_precision']} (protocol); got {PRECISION}")
            if INPUT_NAME == "controls.jsonl":
                frozen = PROTOCOL["scorer_controls"]["controls_sha256"]
                actual = hashlib.sha256(INPUT_PATH.read_bytes()).hexdigest()
                assert actual == frozen, f"controls.jsonl {actual[:16]} differs from the protocol's {frozen[:16]}; upload the frozen file"
            n_items = sum(1 for _ in INPUT_PATH.open(encoding="utf-8"))
            print("colab:", IN_COLAB, "| root:", ROOT)
            print("records file:", RECORDS_PATH.name, f"({RECORDS_PATH.stat().st_size / 2**20:.1f} MiB)")
            print("input:", INPUT_NAME, f"{n_items} rows, sha256 {hashlib.sha256(INPUT_PATH.read_bytes()).hexdigest()[:16]}")
            print("output:", OUT_PATH, "(exists: scores below will resume)" if OUT_PATH.exists() else "(new)")
            say("1/6 setup", True, f"{n_items} rows in the input file; precision {PRECISION}"
                + (f" (check mode: only {CHECK_PER_KIND} per kind are scored)" if PRECISION_CHECK else "")
                + f"; protocol state = {PROTOCOL['state']}")
        '''),
        code('''
            import torch
            assert torch.cuda.is_available(), "Select a GPU runtime (T4): Runtime > Change runtime type"
            GPU = torch.cuda.get_device_name(0)
            print("torch", torch.__version__, "| cuda", torch.version.cuda)
            say("2/6 gpu", True, GPU)
        '''),
        md("## Install the scorers\nThe installed versions and checkpoint commits go into the receipt and become the pins."),
        code('''
            INSTALL_LOG = {}
            def pip(label, *args):
                result = subprocess.run([sys.executable, "-m", "pip", "install", "-q", *args], capture_output=True, text=True)
                INSTALL_LOG[label] = {"returncode": result.returncode, "tail": (result.stderr or result.stdout)[-400:]}
                print(label, "ok" if result.returncode == 0 else "FAILED")
                if result.returncode:
                    print("   ", INSTALL_LOG[label]["tail"])
            pip("AlignScore", "git+https://github.com/yuh-zha/AlignScore.git")
            if INSTALL_LOG["AlignScore"]["returncode"]:
                # AlignScore pins torch<2, which Colab cannot satisfy; try the package without its pins.
                pip("AlignScore-no-deps", "--no-deps", "git+https://github.com/yuh-zha/AlignScore.git")
                pip("AlignScore-runtime-deps", "pytorch-lightning", "sentencepiece")
            pip("spacy", "spacy")
            subprocess.run([sys.executable, "-m", "spacy", "download", "en_core_web_sm"], capture_output=True)
            pip("MiniCheck", "minicheck @ git+https://github.com/Liyan06/MiniCheck.git@main")
            import nltk  # recent NLTK needs punkt_tab, which the scorers do not download
            for resource in ("punkt", "punkt_tab"):
                nltk.download(resource, quiet=True)
            # Importability is what matters, not pip's exit code.
            import importlib, importlib.metadata as im
            from experiments.scripts import tib_summ_v2_scoring as sc
            print("transformers.AdamW alias added for AlignScore:", sc.ensure_transformers_adamw())
            IMPORTABLE = {}
            for module, dist in (("alignscore", "alignscore"), ("minicheck", "minicheck")):
                try:
                    importlib.import_module(module)
                    try:
                        IMPORTABLE[module] = "version " + im.version(dist)
                    except im.PackageNotFoundError:
                        IMPORTABLE[module] = "importable (no version metadata)"
                except Exception as exc:
                    IMPORTABLE[module] = f"{type(exc).__name__}: {exc}"
            for module, state in IMPORTABLE.items():
                print(f"  {module:11s}", state)
            import torch as _t
            if _t.__version__ != torch.__version__:
                print("  torch changed during install:", torch.__version__, "->", _t.__version__)
            ready = all(not str(s).startswith(("ImportError", "ModuleNotFoundError", "OSError")) for s in IMPORTABLE.values())
            say("3/6 install", ready, "both scorers importable" if ready else
                "a scorer cannot be imported; restart the session once (Runtime > Restart session) and rerun, "
                "and if it still fails stop and report - do not substitute a scorer")
        '''),
        md("## Score\nA scorer that fails to load or raises while scoring is shown here and the run continues with the other; rows already written are kept and a rerun resumes it. The receipt records which ran."),
        code('''
            from experiments.scripts import tib_summ_v2_scoring as sc
            ITEMS = sc.read_jsonl(INPUT_PATH)
            if PRECISION_CHECK:
                ITEMS = sc.check_sample(ITEMS, CHECK_PER_KIND)
            print("precision:", PRECISION, "| items:", len(ITEMS))
            SOURCES = sc.load_sources(RECORDS_PATH, {i["record_id"] for i in ITEMS})
            print(len(ITEMS), "items,", len(SOURCES), "sources")
            SCORERS, LOAD_ERRORS = sc.load_scorers()
            print("loaded:", list(SCORERS)); print("unavailable:", LOAD_ERRORS)
            import traceback
            TIMING, RUN_ERRORS = {}, {}
            for name, (score_claims, info) in SCORERS.items():
                t0 = time.perf_counter()
                try:
                    done = sc.score_items(ITEMS, SOURCES, name, sc.with_precision(score_claims, PRECISION), OUT_PATH, ID_FIELD,
                                          on_row=lambda n, r: print(n, end=" ") if n % 200 == 0 else None)
                except Exception:  # keep rows already written, run the next scorer; rerunning resumes this one
                    done, RUN_ERRORS[name] = 0, traceback.format_exc()[-1500:]
                    print(f"\\n{name} FAILED while scoring:\\n{RUN_ERRORS[name]}")
                elapsed = time.perf_counter() - t0
                TIMING[name] = {"scored_now": done, "seconds": elapsed, "seconds_per_claim": elapsed / done if done else None}
                total = sum(1 for r in sc.read_jsonl(OUT_PATH) if r["scorer"] == name)
                say(f"4/6 score {name}", name not in RUN_ERRORS,
                    f"{done} scored now, {total}/{len(ITEMS)} in file, {TIMING[name]['seconds']:.0f}s")
            for name in LOAD_ERRORS:
                say(f"4/6 score {name}", False, "not loaded: " + LOAD_ERRORS[name][:200])
        '''),
        md("## Receipt and gate\nThe receipt has versions and hashes only, no text. Copy `control_scores.jsonl` and the receipt back to the project."),
        code('''
            rows = sc.read_jsonl(OUT_PATH)
            receipt = {
                "schema_version": 1, "protocol_id": PROTOCOL["protocol_id"], "gpu": GPU,
                "python": platform.python_version(), "torch": torch.__version__,
                "scorers": {n: info for n, (_, info) in SCORERS.items()}, "unavailable": LOAD_ERRORS,
                "precision": PRECISION, "precision_check": PRECISION_CHECK,
                "run_errors": RUN_ERRORS, "install_log": INSTALL_LOG,"timing": TIMING, "input": INPUT_NAME,
                "input_sha256": hashlib.sha256(INPUT_PATH.read_bytes()).hexdigest(),
                "rows_per_scorer": {n: sum(1 for r in rows if r["scorer"] == n) for n in sc.SCORERS},
                "scores_sha256": hashlib.sha256(OUT_PATH.read_bytes()).hexdigest(),
            }
            receipt_path = DATA_DIR / (OUT_PATH.stem + "_receipt.json")
            receipt_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
            print(json.dumps({k: receipt[k] for k in ("scorers", "unavailable", "run_errors", "rows_per_scorer", "timing")}, indent=1))
            complete = all(receipt["rows_per_scorer"][n] == len(ITEMS) for n in sc.SCORERS)
            say("5/6 receipt", complete, f"saved {receipt_path.name}; rows per scorer {receipt['rows_per_scorer']} of {len(ITEMS)}"
                + ("" if complete else " (incomplete: fix the failed scorer and rerun, the finished rows are kept)"))
        '''),
        code('''
            if INPUT_NAME != "controls.jsonl":
                say("6/6 gate", True, "skipped (not the controls file)")
            else:
                from experiments.scripts import tib_summ_v2_scorer_gate as gate
                g2 = PROTOCOL["gates"]["g2_scorer_validity"]
                try:
                    report = gate.evaluate(ITEMS, rows, g2)  # ITEMS is the sample in a precision check
                except ValueError as exc:
                    report = None
                    say("6/6 gate", False, f"not computed: {exc}")
                if report:
                    print(f"thresholds: AUROC >= {g2['min_auroc']}, false-flag rate on faithful controls <= "
                          f"{g2['max_false_flag_rate_on_faithful_controls']:.0%} (prob < {g2['flag_threshold']})\\n")
                    for name, result in report["scorers"].items():
                        if result["status"] == "not_run":
                            print(f"{name:26s} NOT RUN"); continue
                        print(f"{name:26s} {result['status'].upper():5s} AUROC {result['auroc']:.3f}  "
                              f"false-flag {result['false_flag_rate']:.1%}")
                        for kind, k in result["by_kind"].items():
                            print(f"    {kind:13s} n={k['n']:3d}  mean prob {k['mean_prob']:.3f}  flagged {k['share_flagged']:.1%}")
                    say("6/6 gate", bool(report["valid_scorers"]), "valid_scorers = " + str(report["valid_scorers"]))
        '''),
        md("## Precision check only: fp16 against the fp32 control scores\\nSpeed per claim, and whether fp16 gives the same probabilities and flags. The limits were set in the code before the first fp16 run."),
        code('''
            if not PRECISION_CHECK:
                say("check precision", True, "skipped (PRECISION_CHECK is False)")
            else:
                reference_path = DATA_DIR / REFERENCE_NAME
                assert reference_path.exists(), f"Missing input: {reference_path}"
                comparison = sc.compare_scores(sc.read_jsonl(reference_path), rows,
                                               PROTOCOL["gates"]["g2_scorer_validity"]["flag_threshold"])
                fp32_seconds = {"minicheck_roberta_large": 2675 / 1800, "alignscore_large": 3500 / 1800}  # phase 4, T4
                for name, c in comparison.items():
                    per_claim = TIMING.get(name, {}).get("seconds_per_claim")
                    speed = f"{per_claim:.2f} s/claim (fp32 {fp32_seconds[name]:.2f})" if per_claim else "timing: nothing newly scored"
                    print(f"{name:26s} n={c['n']} mean|diff|={c['mean_abs_diff']:.4f} max|diff|={c['max_abs_diff']:.4f} "
                          f"flag disagreement={c['flag_disagreement']:.1%} | {speed}")
                ok = len(comparison) == len(sc.SCORERS) and all(c["equivalent"] for c in comparison.values())
                (DATA_DIR / "precision_check.json").write_text(json.dumps(
                    {"limits": {"max_flag_disagreement": sc.FP16_MAX_FLAG_DISAGREEMENT, "max_mean_abs_diff": sc.FP16_MAX_MEAN_ABS_DIFF},
                     "comparison": comparison, "timing": TIMING, "gpu": GPU}, indent=2), encoding="utf-8")
                say("check precision", ok, "fp16 equivalent to fp32 within the limits" if ok else
                    "fp16 differs beyond the limits: keep PRECISION = fp32")
        '''),
    ]
    notebook = nbformat.v4.new_notebook(cells=cells)
    notebook.metadata["accelerator"] = "GPU"
    return notebook


def build_bundle() -> Path:
    BUNDLE.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(BUNDLE, "w", zipfile.ZIP_DEFLATED) as bundle:
        for name in BUNDLE_FILES:
            path = ROOT / name
            if name.endswith("__init__.py") and not path.exists():
                bundle.writestr(name, "")
            else:
                bundle.write(path, name)
    return BUNDLE


def main():
    notebook = build_notebook()
    nbformat.validate(notebook)
    nbformat.write(notebook, NOTEBOOK)
    print(NOTEBOOK, build_bundle())


if __name__ == "__main__":
    main()
