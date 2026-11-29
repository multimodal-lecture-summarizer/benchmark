"""Build the tib-summ-v2 generation notebook and its code bundle (nothing is executed).

    python -m experiments.scripts.build_tib_summ_v2_generate_notebook

One notebook for dev now and the test run later: SYSTEMS, PHASE and the ID list are variables of the first
cells. LED and BART run in one session (transformers), Qwen in its own (vLLM with pinned versions).
"""
from __future__ import annotations

import hashlib
import textwrap
import zipfile
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "experiments/notebooks/tib-summ-v2-generate-colab-t4.ipynb"
BUNDLE = ROOT / "research-data/tib-summ-v2/tib-summ-v2-generate-code.zip"
PROTOCOL_PATH = "experiments/registry/protocols/tib-summ-v2/protocol.json"
SPLIT_PATH = "experiments/registry/protocols/tib-summ-v2/split.json"
VLLM_PIN, TRANSFORMERS_PIN = "vllm==0.11.0", "transformers==4.57.1"
# LED and BART run on the application's and the v1 benchmark's version, not whatever Colab ships.
SEQ2SEQ_PIN = "transformers==4.57.6"
BUNDLE_FILES = [
    "experiments/__init__.py",
    "experiments/scripts/__init__.py",
    "experiments/scripts/summary_delivery.py",
    "experiments/scripts/tib_summ_v2_generate.py",
    "experiments/scripts/tib_summ_v2_controls.py",
    "experiments/scripts/tib_summ_v2_scoring.py",
    "experiments/scripts/tib_summary_constructors.py",
    "experiments/scripts/tib_benchmark_output.py",
    "experiments/scripts/tib_benchmark_adapter_cpu.py",
    "experiments/scripts/tib_benchmark_adapter_budget.py",
    PROTOCOL_PATH,
    SPLIT_PATH,
]


def code(source: str):
    return nbformat.v4.new_code_cell(textwrap.dedent(source).strip("\n"))


def md(source: str):
    return nbformat.v4.new_markdown_cell(textwrap.dedent(source).strip("\n"))


def protocol_sha() -> str:
    return hashlib.sha256((ROOT / PROTOCOL_PATH).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def build_notebook() -> nbformat.NotebookNode:
    cells = [
        md(f'''
            # tib-summ-v2: generation on Colab T4 (dev now, test later)

            Generates summaries for the protocol candidates and CPU controls and appends one row per
            (system, length parameter, record) to `dev_outputs.jsonl` on Drive (private: it holds TIB-derived text).
            Rows are checkpointed one by one, so running the notebook again resumes; failed rows are retried and an
            over-long Qwen prompt is final. **Choose a T4 GPU runtime** except for the CPU controls.

            Inputs in Drive `MyDrive/TIB_SUMM_V2/`: `tib-summ-v2-generate-code.zip`, `canonical_records.jsonl.gz`
            and, for `PHASE = "rest"`, `dev_selection.json`.

            **Order.** 1) `SMOKE = True` to check the setup (5 records, the largest parameter, prints peak VRAM).
            2) `PHASE = "grid"`, `SMOKE = False` (every grid value on the protocol's `grid_records`: all 120 dev
            records). A disconnected session resumes by running again. 3) `SYSTEMS = ["lead3", "lexrank"]`,
            `PHASE = "controls"` (CPU, all records). 4) Back on the PC: run the dev report, which writes
            `dev_selection.json`. `PHASE = "rest"` has nothing to do when the grid already covers every record.

            **The test run** (`PHASE = "test"`, `SMOKE = False`) needs the protocol locked (`locked_for_test`). It writes
            `test_outputs.jsonl`: run `["led", "bart"]` on a T4, then `["lead3", "lexrank"]`. Each task is generated once;
            failed rows stay (only an out-of-memory row is tried once more). Never open the output file; the notebook
            prints counts, flags and times only. If it stops on failures in a row, stop and report.

            Sessions: `["led", "bart"]`. (`qwen25_7b_awq` was excluded at dev; its cell stays for the record and needs
            its own session because of the vLLM pins.)
            Written against the libraries' documented APIs; not executed before the first Colab run.
        '''),
        code(f'''
            import hashlib, json, platform, subprocess, sys, time, zipfile
            from pathlib import Path

            SYSTEMS = ["led", "bart"]   # or ["qwen25_7b_awq"], or ["lead3", "lexrank"]
            PHASE = "grid"              # dev: "grid" | "rest" | "all" | "controls"; the one test run: "test"
            SMOKE = True                # True: 5 dev records, separate output file; must be False for "test"
            SMOKE_PARAMS = None         # None: the largest grid value; or grid values to probe, e.g. [256, 320, 384] for Qwen
            EXPECTED_PROTOCOL_SHA256 = "{protocol_sha()}"

            def say(step, ok, message):
                print(f"\\n===== [{{step}}] {{'OK  ' if ok else 'FAIL'}} {{message}}")

            IN_COLAB = "google.colab" in sys.modules
            if IN_COLAB:
                from google.colab import drive
                drive.mount("/content/drive")
                DRIVE_DIR = Path("/content/drive/MyDrive/TIB_SUMM_V2")
                ROOT = Path("/content/summ_v2_gen"); ROOT.mkdir(exist_ok=True)
                with zipfile.ZipFile(DRIVE_DIR / "tib-summ-v2-generate-code.zip") as bundle:
                    bundle.extractall(ROOT)
                RECORDS_PATH, DATA_DIR = DRIVE_DIR / "canonical_records.jsonl.gz", DRIVE_DIR
            else:
                here = Path.cwd()
                ROOT = next(p for p in [here, *here.parents] if (p / "experiments/scripts/tib_summ_v2_generate.py").exists())
                RECORDS_PATH = ROOT / "research-data/tib-qualification-261019-1703/eda/canonical_records.jsonl.gz"
                DATA_DIR = ROOT / "research-data/tib-summ-v2"
            sys.path.insert(0, str(ROOT))
            assert PHASE in ("grid", "rest", "all", "controls", "test")
            TEST = PHASE == "test"
            if TEST:  # test outputs are made once, on Colab, with no text ever printed
                assert IN_COLAB, "the test run happens on Colab only"
                assert not SMOKE and SMOKE_PARAMS is None, "set SMOKE = False and SMOKE_PARAMS = None for the test run"
            protocol_file = ROOT / "{PROTOCOL_PATH}"
            actual = hashlib.sha256(protocol_file.read_bytes().replace(b"\\r\\n", b"\\n")).hexdigest()
            assert actual == EXPECTED_PROTOCOL_SHA256, (
                f"protocol hash {{actual[:16]}} differs from the notebook's {{EXPECTED_PROTOCOL_SHA256[:16]}}: "
                "upload the latest tib-summ-v2-generate-code.zip and the matching notebook, restart, run again")
            OUT_PATH = DATA_DIR / ("test_outputs.jsonl" if TEST else "dev_smoke.jsonl" if SMOKE else "dev_outputs.jsonl")
            say("1/7 setup", True, f"systems {{SYSTEMS}} | phase {{PHASE}} | smoke {{SMOKE}} | output {{OUT_PATH.name}}")
        '''),
        code('''
            NEURAL_RUN = any(s in ("led", "bart", "qwen25_7b_awq") for s in SYSTEMS)
            GPU = "none (CPU controls)"
            if NEURAL_RUN:
                probe = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                                       capture_output=True, text=True)
                GPU = probe.stdout.strip()
                assert "T4" in GPU, "Select a T4 GPU runtime (Runtime > Change runtime type)"
            say("2/7 gpu", True, GPU)
        '''),
        md(f"## Install pinned versions\nLED/BART sessions need `{SEQ2SEQ_PIN}` (the application's version; transformers 5 breaks the call "
           f"path). Qwen sessions need `{VLLM_PIN}` with `{TRANSFORMERS_PIN}`. If a pin is not installed, the cell installs it and "
           "stops: restart the session (Runtime > Restart session) and run again from the top."),
        code(f'''
            import importlib.metadata as im
            def installed(name):
                try:
                    return im.version(name)
                except im.PackageNotFoundError:
                    return None
            qwen_run, seq2seq_run = "qwen25_7b_awq" in SYSTEMS, any(s in SYSTEMS for s in ("led", "bart"))
            assert not (qwen_run and seq2seq_run), "run Qwen and LED/BART in separate sessions (different transformers pins)"
            SPECS = ["{VLLM_PIN}", "{TRANSFORMERS_PIN}"] if qwen_run else (["{SEQ2SEQ_PIN}"] if seq2seq_run else [])
            PINS = dict(spec.split("==") for spec in SPECS)
            if any(installed(n) != v for n, v in PINS.items()):
                result = subprocess.run([sys.executable, "-m", "pip", "install", "-q", *SPECS], capture_output=True, text=True)
                assert result.returncode == 0, (result.stderr or result.stdout)[-600:]
                say("3/7 install", False, f"installed {{SPECS}}: restart the session (Runtime > Restart session) and run again from the top")
                raise SystemExit("restart required")
            # The version the interpreter really imports, not only what pip lists (a stale import survives an install).
            if SPECS:
                import transformers
                assert transformers.__version__ == PINS["transformers"], (
                    f"transformers {{transformers.__version__}} is still imported: restart the session and run again")
            say("3/7 install", True, ", ".join(f"{{n}} {{installed(n)}}" for n in PINS) or "nothing to install for these systems")
        '''),
        md("## Records and tasks"),
        code('''
            from experiments.scripts import tib_summ_v2_generate as gen
            from experiments.scripts import tib_summ_v2_controls as ctl
            PROTOCOL = gen.load_protocol(ROOT / "experiments/registry/protocols/tib-summ-v2/protocol.json")
            PRIMARY_CAP, CAPS = gen.word_caps(PROTOCOL)
            from experiments.scripts import tib_summ_v2_scoring as sc
            SPLIT_FILE = ROOT / "experiments/registry/protocols/tib-summ-v2/split.json"
            if TEST:
                assert PROTOCOL.get("state") == gen.TEST_STATE, f"protocol is not locked for the test run: {PROTOCOL.get('state')}"
                SPLIT = json.loads(SPLIT_FILE.read_text(encoding="utf-8"))
                RECORDS = gen.split_records(SPLIT, PROTOCOL, "test")          # refused unless the sealed ID hash matches
                PREFLIGHT = gen.split_records(SPLIT, PROTOCOL, "dev")[0]      # one dev record to prove the session works
                SOURCES = sc.load_sources(RECORDS_PATH, [r["record_id"] for r in RECORDS] + [PREFLIGHT["record_id"]])
            else:
                SOURCES, STRATA, SPLIT = ctl.load_dev_sources(SPLIT_FILE, RECORDS_PATH)
                RECORDS = [{"record_id": r, "stratum": STRATA[r]} for r in sorted(SOURCES)]
                GRID_N = PROTOCOL["tuned_on_dev"]["grid_records"]
                _subset = gen.grid_subset(RECORDS, GRID_N, PROTOCOL["tuned_on_dev"]["grid_subset"]["seed"])
                assert gen.sha256_text("\\n".join(sorted(r["record_id"] for r in _subset))) == PROTOCOL["tuned_on_dev"]["grid_subset"]["ids_sha256"], \\
                    "the grid subset differs from the one sealed in the protocol"
            RUN_STARTED_UTC = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
            RECEIPT = {"models": {}, "timing": {}, "peak_vram_gib": {}}
            SELECTION = {}
            if PHASE == "rest":
                chosen = json.loads((DATA_DIR / "dev_selection.json").read_text(encoding="utf-8"))["selection"]
                SELECTION = {s: chosen[s]["selected"] for s in chosen}
            def traced(fn):
                """In a smoke run, show the full traceback of a failing task (rows only keep the exception type)."""
                def wrapped(task):
                    try:
                        return fn(task)
                    except Exception:
                        if SMOKE:
                            import traceback
                            print(traceback.format_exc()[-2500:])
                        raise
                return wrapped

            def progress(to_do, started):
                """Every 10 rows: rows done in this run, mean seconds per row and the time left for this system."""
                def on_row(n, row):
                    if n % 10 == 0 or n == to_do:
                        each = (time.perf_counter() - started) / n
                        print(f"{n}/{to_do} {row['status']} | {each:.0f}s/row | ~{each * (to_do - n) / 3600:.1f}h left")
                return on_row

            TASKS = {}
            for system in SYSTEMS:
                if TEST:
                    TASKS[system] = gen.test_tasks(RECORDS, PROTOCOL, system)
                    continue
                tasks = gen.phase_tasks(PHASE, RECORDS, PROTOCOL, system, selected=SELECTION.get(system), grid_n=GRID_N)
                if SMOKE:
                    grid = gen.grid_values(PROTOCOL, system)
                    probe = SMOKE_PARAMS if SMOKE_PARAMS and system not in gen.CONTROLS else [max(grid, key=lambda v: -1 if v is None else v)]
                    assert set(probe) <= set(grid), f"SMOKE_PARAMS {probe} must be values of {system}'s grid {grid}"
                    tasks = gen.plan_tasks(RECORDS[:5], system, probe)
                TASKS[system] = tasks
            done = {s: len(gen.latest_rows([r for r in gen.read_rows(OUT_PATH) if r["system"] == s and r["status"] == "ok"])) for s in SYSTEMS}
            say("4/7 tasks", True, f"{len(RECORDS)} {'TEST' if TEST else 'dev'} records; tasks { {s: len(t) for s, t in TASKS.items()} }; already done {done}")
        '''),
        md("## CPU controls (lead3, lexrank)"),
        code('''
            for system in [s for s in SYSTEMS if s in gen.CONTROLS]:
                t0 = time.perf_counter()
                written = gen.run_tasks(TASKS[system], lambda t: gen.control_outcome(t["system"], SOURCES[t["record_id"]], CAPS),
                                        OUT_PATH, PRIMARY_CAP, CAPS, test_run=TEST)
                rows = [r for r in gen.latest_rows(gen.read_rows(OUT_PATH)).values() if r["system"] == system]
                bad = sum(r["status"] != "ok" for r in rows)
                say(f"5/7 {system}", bad == 0, f"{written} written, {len(rows)} rows, {bad} failed, {time.perf_counter() - t0:.0f}s")
        '''),
        md('''
            ## LED and BART (map-reduce)
            Same algorithm as the application's LED summarizer. `min_new_tokens` applies to the final note only.
            The checkpoint's generation_config is printed and goes into the receipt (BART inherits several decode settings from it).
        '''),
        code('''
            for system in [s for s in SYSTEMS if s in ("led", "bart")]:
                import torch
                from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
                profile = PROTOCOL["profiles"][system]
                t_load = time.perf_counter()
                tok = AutoTokenizer.from_pretrained(profile["checkpoint"], revision=profile["revision"])
                model = AutoModelForSeq2SeqLM.from_pretrained(profile["checkpoint"], revision=profile["revision"],
                                                              dtype=torch.float16, attn_implementation="eager").to("cuda").eval()
                load_seconds = time.perf_counter() - t_load
                print(system, "generation_config:", model.generation_config.to_dict())
                decode = {k: v for k, v in profile["decode"].items() if k != "inherits_checkpoint_generation_config"}
                budgets = profile["map_reduce_tokens"]
                payload_cap = profile["encoder_cap"] - 2  # <s> ... </s>
                pad_multiple = 1024 if system == "led" else 1
                encode = lambda text: tok.encode(text, add_special_tokens=False)

                def call(ids, budget, min_new, tok=tok, model=model, decode=decode, pad_multiple=pad_multiple, system=system):
                    wrapped = tok.build_inputs_with_special_tokens(ids)
                    padded = -(-len(wrapped) // pad_multiple) * pad_multiple
                    pad = padded - len(wrapped)
                    input_ids = torch.tensor([wrapped + [tok.pad_token_id] * pad], device="cuda")
                    attention = torch.tensor([[1] * len(wrapped) + [0] * pad], device="cuda")
                    extra = {}
                    if system == "led":  # global attention on the first token only
                        glob = torch.zeros_like(input_ids); glob[:, 0] = 1
                        extra["global_attention_mask"] = glob
                    if min_new > 0:
                        extra["min_new_tokens"] = min_new
                    with torch.no_grad():
                        out = model.generate(input_ids=input_ids, attention_mask=attention, max_new_tokens=budget, **decode, **extra)[0]
                    # The checkpoint may force an EOS at the budget (BART does), so a final EOS proves nothing:
                    # the budget was hit when the generated length (minus the decoder start token) reaches it.
                    return tok.decode(out, skip_special_tokens=True), out.shape[-1] - 1 >= budget

                def generate_one(task, encode=encode, call=call, budgets=budgets, payload_cap=payload_cap):
                    min_new = int(task["param"] or 0)
                    torch.cuda.synchronize(); started = time.perf_counter()
                    text, hit = gen.map_reduce(
                        encode(SOURCES[task["record_id"]]), encode,
                        lambda ids, budget: call(ids, budget, min_new if budget == budgets["final"] else 0),
                        payload_cap, budgets["map"], budgets["reduce"], budgets["final"])
                    torch.cuda.synchronize()
                    return {"raw": text, "hit_budget": hit, "seconds": time.perf_counter() - started}

                if TEST:  # on a dev record, written nowhere: a broken session must fail here, not on test rows
                    probe_task = {**PREFLIGHT, "system": system, "param": TASKS[system][0]["param"]}
                    probe_row = gen.make_row(probe_task, generate_one(probe_task), PRIMARY_CAP, CAPS)
                    assert probe_row["status"] == "ok", f"preflight failed: {probe_row['error']}"
                    print(system, "preflight ok on one dev record")
                torch.cuda.reset_peak_memory_stats()
                t0 = time.perf_counter()
                written = gen.run_tasks(TASKS[system], traced(generate_one), OUT_PATH, PRIMARY_CAP, CAPS, test_run=TEST,
                                        on_row=progress(len(gen.pending_tasks(TASKS[system], gen.read_rows(OUT_PATH), TEST)), t0))
                rows = [r for r in gen.latest_rows(gen.read_rows(OUT_PATH)).values() if r["system"] == system]
                bad = sum(r["status"] != "ok" for r in rows)
                RECEIPT["models"][system] = {"checkpoint": profile["checkpoint"], "revision": profile["revision"],
                                             "load_seconds": load_seconds, "generation_config": model.generation_config.to_dict()}
                RECEIPT["timing"][system] = time.perf_counter() - t0
                RECEIPT["peak_vram_gib"][system] = torch.cuda.max_memory_allocated() / 2**30
                say(f"6/7 {system}", bad == 0, f"{written} written, {len(rows)} rows, {bad} failed, {RECEIPT['timing'][system]:.0f}s, "
                    f"peak VRAM {RECEIPT['peak_vram_gib'][system]:.1f} GiB")
                del model, tok; gc_ = __import__("gc"); gc_.collect(); torch.cuda.empty_cache()
        '''),
        md("## Qwen2.5-7B-Instruct-AWQ (vLLM, one prompt per record, batch of 1 so GPU-seconds are per record)"),
        code('''
            if "qwen25_7b_awq" in SYSTEMS:
                import os, torch
                os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"  # in-process engine: a crash shows as a traceback
                from vllm import LLM, SamplingParams
                profile = PROTOCOL["profiles"]["qwen25_7b_awq"]
                t_load = time.perf_counter()
                llm = LLM(model=profile["checkpoint"], revision=profile["revision"], tokenizer_revision=profile["revision"],
                          quantization=profile["quantization"], dtype=profile["dtype"], max_model_len=profile["max_model_len"],
                          gpu_memory_utilization=0.80, max_num_batched_tokens=2048, seed=profile["decode"]["seed"], max_num_seqs=1)
                load_seconds = time.perf_counter() - t_load
                tokenizer = llm.get_tokenizer()
                target_words = profile["prompt_target_words"]  # fixed; the tuned knob is min_tokens

                def generate_one(task):
                    sampling = SamplingParams(temperature=0, top_p=1, max_tokens=profile["decode"]["max_new_tokens"],
                                              min_tokens=task["param"], seed=profile["decode"]["seed"])
                    ids = list(tokenizer.apply_chat_template(gen.qwen_messages(SOURCES[task["record_id"]], target_words),
                                                             add_generation_prompt=True, tokenize=True, return_dict=False))
                    if len(ids) + profile["decode"]["max_new_tokens"] > profile["max_model_len"]:
                        return {"error": "prompt_too_long"}
                    started = time.perf_counter()
                    out = llm.generate([{"prompt_token_ids": ids}], sampling, use_tqdm=False)[0].outputs[0]
                    return {"raw": out.text, "hit_budget": out.finish_reason == "length", "seconds": time.perf_counter() - started}

                torch.cuda.reset_peak_memory_stats()
                t0 = time.perf_counter()
                written = gen.run_tasks(TASKS["qwen25_7b_awq"], traced(generate_one), OUT_PATH, PRIMARY_CAP, CAPS,
                                        on_row=lambda n, r: print(n, r["status"], end=" | ") if n % 10 == 0 else None)
                rows = [r for r in gen.latest_rows(gen.read_rows(OUT_PATH)).values() if r["system"] == "qwen25_7b_awq"]
                bad = sum(r["status"] != "ok" for r in rows)
                RECEIPT["models"]["qwen25_7b_awq"] = {"checkpoint": profile["checkpoint"], "revision": profile["revision"],
                                                      "load_seconds": load_seconds, "prompt_sha256": gen.QWEN_PROMPT_SHA256}
                RECEIPT["timing"]["qwen25_7b_awq"] = time.perf_counter() - t0
                RECEIPT["peak_vram_gib"]["qwen25_7b_awq"] = torch.cuda.max_memory_allocated() / 2**30
                say("6/7 qwen25_7b_awq", bad == 0, f"{written} written, {len(rows)} rows, {bad} failed, "
                    f"{RECEIPT['timing']['qwen25_7b_awq']:.0f}s, peak VRAM {RECEIPT['peak_vram_gib']['qwen25_7b_awq']:.1f} GiB")
            else:
                say("6/7 qwen25_7b_awq", True, "not in SYSTEMS")
        '''),
        md("## Summary and receipt\nThe receipt has counts, timings and versions only, no text."),
        code('''
            latest = gen.latest_rows(gen.read_rows(OUT_PATH))
            counts = {}
            for row in latest.values():
                entry = counts.setdefault(f"{row['system']}@{row['param']}", {"ok": 0, "failed": 0, "no_eos": 0, "repetition": 0, "underfill": 0, "gpu_seconds": 0.0})
                entry["ok" if row["status"] == "ok" else "failed"] += 1
                if row["status"] == "ok":
                    for flag in ("no_eos", "repetition", "underfill"):
                        entry[flag] += int(row["flags"][flag])
                    entry["gpu_seconds"] += row["gpu_seconds"] or 0.0
            print(f"{'system@param':26s} {'ok':>4s} {'fail':>4s} {'noEOS':>5s} {'rep':>4s} {'under':>5s} {'GPU s/rec':>9s}")
            for name, e in sorted(counts.items()):
                print(f"{name:26s} {e['ok']:4d} {e['failed']:4d} {e['no_eos']:5d} {e['repetition']:4d} {e['underfill']:5d} {e['gpu_seconds'] / max(e['ok'], 1):9.1f}")
            if SMOKE:  # word counts and flags only, never text
                print("\\nper record (this run's systems): words written -> words delivered at the primary cap")
                for row in sorted(latest.values(), key=lambda r: (r["system"], str(r["param"]), r["record_id"])):
                    if row["status"] == "ok" and row["system"] in SYSTEMS:
                        marks = [f for f in ("underfill", "no_eos", "repetition", "truncated_tail", "forced_cut") if row["flags"][f]]
                        print(f"  {row['system']}@{row['param']} {row['record_id']:12s} {row['raw_words']:4d} -> "
                              f"{len(row['delivered'][str(PRIMARY_CAP)].split()):4d}  {' '.join(marks)}")
            receipt = {"schema_version": 1, "protocol_id": PROTOCOL["protocol_id"], "protocol_sha256": EXPECTED_PROTOCOL_SHA256,
                       "phase": PHASE, "smoke": SMOKE, "systems": SYSTEMS, "gpu": GPU, "python": platform.python_version(),
                       "output_file": OUT_PATH.name, "output_sha256": hashlib.sha256(OUT_PATH.read_bytes()).hexdigest() if OUT_PATH.exists() else None,
                       "packages": {n: installed(n) for n in ("transformers", "torch", "vllm")},
                       "errors": dict(__import__("collections").Counter(
                           f"{r['system']}: {r['error']}" for r in latest.values() if r["status"] != "ok")),
                       "run_started_utc": RUN_STARTED_UTC, "run_finished_utc": time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()),
                       "attempt_rows": len(gen.read_rows(OUT_PATH)), "distinct_tasks": len(latest),
                       "failed_attempts": dict(__import__("collections").Counter(
                           f"{r['system']}: {r['error']}" for r in gen.read_rows(OUT_PATH) if r["status"] != "ok")),
                       "counts": counts, **RECEIPT}
            if receipt["errors"]:
                print("errors:", receipt["errors"])
            name = f"generate_receipt_{'smoke_' if SMOKE else ''}{PHASE}_{'-'.join(SYSTEMS)}_{RUN_STARTED_UTC}.json"  # never overwritten: the run log
            (DATA_DIR / name).write_text(json.dumps(receipt, indent=2), encoding="utf-8")
            say("7/7 receipt", True, f"saved {name}")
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
