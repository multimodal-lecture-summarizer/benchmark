"""Generation side of tib-summ-v2: tasks, map-reduce, delivery, rows and resume. Model calls are injected.

One row per (system, length parameter, record). Rows carry the raw model output, the text delivered at each
protocol word cap (summary_delivery.deliver, shared with the application) and the reliability flags at the
primary cap. Rows hold TIB-derived text, so the output file is private.

Systems: led and bart (encoder-decoder map-reduce), qwen25_7b_awq (one prompt, no chunking), and the CPU
controls lead3 and lexrank. The length parameter is min_new_tokens for led/bart, min_tokens for qwen (its
prompt target is fixed in the protocol), and None for the controls.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Callable

from experiments.scripts.summary_delivery import deliver

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / "experiments/registry/protocols/tib-summ-v2/protocol.json"
SEPARATOR = "\n\n"
MAX_DEPTH = 8
MAX_FAILURES_IN_A_ROW = 3
# Faults of the machine, not of the model: the only failures a test run generates again (once).
INFRASTRUCTURE_ERRORS = ("OutOfMemoryError",)
TEST_STATE = "locked_for_test"
NEURAL = ("led", "bart", "qwen25_7b_awq")
CONTROLS = ("lead3", "lexrank")
QWEN_SYSTEM_PROMPT = "You write abstracts of conference talks."
QWEN_USER_TEMPLATE = (
    "Below is the transcript of a talk. Write the abstract of this talk as one paragraph of about {target_words} "
    "words in English. State the topic, the main points and the conclusions. Use only information that is in the "
    "transcript. Output only the abstract.\n\nTranscript:\n{source}")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_protocol(path: Path = PROTOCOL) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def word_caps(protocol: dict) -> tuple[int, list[int]]:
    """(primary cap, every cap that gets a delivered text: primary plus the secondary-endpoint caps)."""
    primary = protocol["primary_endpoint"]["delivered_word_cap"]
    caps = {primary, *(e["delivered_word_cap"] for e in protocol["secondary_endpoints"])}
    return primary, sorted(caps)


def grid_values(protocol: dict, system: str):
    """The length-parameter grid declared for a system (None for the controls)."""
    if system in CONTROLS:
        return [None]
    tuned = protocol["tuned_on_dev"][system]
    return list(tuned["grid"])


def qwen_messages(source: str, target_words: int) -> list[dict]:
    """The frozen chat messages; only the template is parsed for fields, so braces inside the source are safe."""
    return [{"role": "system", "content": QWEN_SYSTEM_PROMPT},
            {"role": "user", "content": QWEN_USER_TEMPLATE.format(target_words=target_words, source=source)}]


QWEN_PROMPT_SHA256 = sha256_text(json.dumps({"system": QWEN_SYSTEM_PROMPT, "user_template": QWEN_USER_TEMPLATE},
                                            sort_keys=True))


# ---- map-reduce (same algorithm as the application's LED summarizer) --------------------------------------

def map_reduce(source_ids: list[int], encode: Callable[[str], list[int]], generate: Callable[[list[int], int], tuple],
               payload_cap: int, map_tokens: int, reduce_tokens: int, final_tokens: int) -> tuple[str, bool]:
    """Summarize token ids covering every source token; returns (final note, final note hit its token budget).

    generate(ids, max_new_tokens) -> (text, hit_budget). Notes are 'map' calls on payload_cap windows, merged
    by 'reduce' calls until one note remains, which is rewritten by the final call. A lone tail group is reduced
    on its own (as the application does).
    """
    if not source_ids:
        raise ValueError("empty source")

    def note(ids, budget):
        text, hit = generate(ids, budget)
        text = text.strip()
        if not text:
            raise ValueError("empty generated note")
        return text, encode(text), hit

    if len(source_ids) <= payload_cap:
        text, _, hit = note(source_ids, final_tokens)
        return text, hit
    notes = [note(source_ids[i:i + payload_cap], map_tokens) for i in range(0, len(source_ids), payload_cap)]
    separator = encode(SEPARATOR)
    for _ in range(MAX_DEPTH):
        if len(notes) == 1:
            text, _, hit = note(notes[0][1], final_tokens)
            return text, hit
        groups, current, size = [], [], 0
        for item in notes:
            extra = len(item[1]) + (len(separator) if current else 0)
            if current and size + extra > payload_cap:
                groups.append(current)
                current, size = [], 0
                extra = len(item[1])
            current.append(item)
            size += extra
        if current:
            if len(current) == 1 and groups and len(groups[-1]) >= 3:
                current.insert(0, groups[-1].pop())
            groups.append(current)
        reduced = []
        for group in groups:
            payload = []
            for position, item in enumerate(group):
                if position:
                    payload.extend(separator)
                payload.extend(item[1])
            reduced.append(note(payload, reduce_tokens))
        if len(reduced) >= len(notes):
            raise ValueError("reduction does not shrink the note count")
        notes = reduced
    raise ValueError("maximum reduction depth reached")


# ---- CPU controls ------------------------------------------------------------------------------------------

def control_raw(system: str, source: str, word_cap: int) -> str:
    """Raw control selection for one cap: first three sentences (lead3) or LexRank sentences within the cap."""
    from experiments.scripts import tib_benchmark_adapter_cpu as cpu
    if system == "lead3":
        return cpu.lead3(source, word_cap=word_cap)["raw_final"]
    if system == "lexrank":
        return cpu.lexrank(source, word_cap=word_cap)["raw_final"]
    raise ValueError(f"not a control: {system}")


def control_outcome(system: str, source: str, caps: list[int]) -> dict:
    """Outcome of a CPU control: one raw selection per cap (LexRank picks sentences within each cap)."""
    return {"raw_by_cap": {c: control_raw(system, source, c) for c in caps}, "hit_budget": False, "seconds": 0.0}


# ---- rows --------------------------------------------------------------------------------------------------

def task_key(system: str, param, record_id: str) -> str:
    """Identity of one generation. Qwen's key names its knob: rows made while the knob was the prompt's target
    word count share numbers (320) with the min_tokens grid and must not count as done."""
    knob = f"min_tokens={param}" if system == "qwen25_7b_awq" else param
    return f"{system}|{knob}|{record_id}"


def make_row(task: dict, outcome: dict, primary_cap: int, caps: list[int]) -> dict:
    """outcome: {"raw", "hit_budget", "seconds"} or {"error"}; controls may add {"raw_by_cap"}."""
    row = {"key": task_key(task["system"], task["param"], task["record_id"]), "system": task["system"],
           "param": task["param"], "record_id": task["record_id"], "stratum": task["stratum"],
           "gpu_seconds": outcome.get("seconds")}
    raw_by_cap = outcome.get("raw_by_cap") or {c: outcome.get("raw") for c in caps}
    try:
        if outcome.get("error"):
            raise ValueError(outcome["error"])
        delivered = {c: deliver(raw_by_cap[c], c) for c in caps}
    except ValueError as exc:
        row.update(status="failed", error=str(exc), raw=None, raw_sha256=None, delivered=None, flags=None)
        return row
    primary = delivered[primary_cap]
    raw = raw_by_cap[primary_cap]
    row.update(status="ok", error=None, raw=raw, raw_sha256=sha256_text(raw), raw_words=len(raw.split()),
               delivered={str(c): delivered[c]["text"] for c in caps},
               flags={"no_eos": bool(outcome.get("hit_budget")), "repetition": primary["flags"]["repetition"],
                      "underfill": primary["flags"]["underfill"], "truncated_tail": primary["flags"]["truncated_tail"],
                      "forced_cut": primary["flags"]["forced_cut"]})
    return row


def grid_subset(records: list[dict], n: int, seed: int) -> list[dict]:
    """n records spread over the strata in proportion, chosen by a seeded hash (the same subset on every run)."""
    by_stratum: dict[str, list[dict]] = {}
    for r in records:
        by_stratum.setdefault(r["stratum"], []).append(r)
    names = sorted(by_stratum)
    total = len(records)
    raw = {s: n * len(by_stratum[s]) / total for s in names}
    quota = {s: int(raw[s]) for s in names}
    for s in sorted(names, key=lambda s: (-(raw[s] - quota[s]), s))[: n - sum(quota.values())]:
        quota[s] += 1
    chosen = []
    for s in names:
        ordered = sorted(by_stratum[s], key=lambda r: sha256_text(f"{seed}:grid:{r['record_id']}"))
        chosen += ordered[: quota[s]]
    return sorted(chosen, key=lambda r: r["record_id"])


def phase_tasks(phase: str, records: list[dict], protocol: dict, system: str, selected=None, grid_n: int = 40,
                seed: int | None = None) -> list[dict]:
    """Tasks of a dev phase.

    grid: every grid value on the grid subset (tuning).  rest: the selected value on the remaining records.
    all: every grid value on every record.  controls: the CPU controls on every record.
    """
    seed = protocol["statistics"]["seed"] if seed is None else seed
    if system in CONTROLS:
        return plan_tasks(records, system, [None]) if phase in ("controls", "all") else []
    if phase == "controls":
        return []
    grid = grid_values(protocol, system)
    subset = grid_subset(records, grid_n, seed)
    if phase == "grid":
        return plan_tasks(subset, system, grid)
    if phase == "all":
        return plan_tasks(records, system, grid)
    if phase == "rest":
        if selected is None:
            raise ValueError(f"no selected parameter for {system}")
        ids = {r["record_id"] for r in subset}
        return plan_tasks([r for r in records if r["record_id"] not in ids], system, [selected])
    raise ValueError(f"unknown phase {phase!r}")


def split_records(split: dict, protocol: dict, which: str) -> list[dict]:
    """{"record_id", "stratum"} of the dev or test IDs, refused unless the list matches the hash in the protocol."""
    if which not in ("dev", "test"):
        raise ValueError(f"unknown ID set {which!r}")
    ids = sorted(split[f"{which}_ids"])
    sealed = protocol["split"][f"{which}_ids_sha256"]
    if sha256_text("\n".join(ids)) != sealed:
        raise ValueError(f"the {which} ID list does not match the hash sealed in the protocol")
    return [{"record_id": r, "stratum": split["strata"][r]} for r in ids]


def test_tasks(records: list[dict], protocol: dict, system: str) -> list[dict]:
    """The one test run: each candidate at its selected parameter, and the controls, on every test record."""
    if protocol.get("state") != TEST_STATE:
        raise ValueError(f"the test run needs the protocol locked ({TEST_STATE}); it is {protocol.get('state')!r}")
    if system in protocol["candidates"]:
        return plan_tasks(records, system, [protocol["selected_parameters"][system]])
    if system in protocol["controls"]:
        return plan_tasks(records, system, [None])
    raise ValueError(f"{system} is not a candidate or control of the locked protocol")


def read_rows(path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    # Iterate the file, not str.splitlines(): rows keep U+2028/U+2029 unescaped inside strings.
    with path.open(encoding="utf-8", newline="\n") as handle:
        lines = [line for line in handle if line.strip()]
    for index, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if index != len(lines) - 1:
                raise ValueError(f"{path.name}: line {index + 1} is not valid JSON (only a torn last line is tolerated)")
    return rows


def repair_tail(path) -> bool:
    """Cut a torn last line (no trailing newline) so the next append starts on a fresh line."""
    path = Path(path)
    if not path.exists():
        return False
    data = path.read_bytes()
    if not data or data.endswith(b"\n"):
        return False
    path.write_bytes(data[: data.rfind(b"\n") + 1])
    return True


def plan_tasks(records: list[dict], system: str, params: list) -> list[dict]:
    """records: {"record_id", "stratum"} in the order to run; one task per (param, record)."""
    return [{"system": system, "param": p, "record_id": r["record_id"], "stratum": r["stratum"]}
            for p in params for r in records]


def pending_tasks(tasks: list[dict], rows: list[dict], test_run: bool = False) -> list[dict]:
    """Tasks still to generate.

    Dev: failed rows are generated again, except an over-long prompt (final).
    Test: every row is final, so a model failure stays in the G1 denominator; the one exception is an
    infrastructure fault (INFRASTRUCTURE_ERRORS), which is run again once. Both attempts stay in the file.
    A task with no row (a lost session) is simply still to do.
    """
    final = {r["key"] for r in rows if r["status"] == "ok" or r.get("error") == "prompt_too_long"}
    if test_run:
        attempts: dict[str, int] = {}
        for r in rows:
            attempts[r["key"]] = attempts.get(r["key"], 0) + 1
        final |= {r["key"] for r in rows if r["status"] != "ok"
                  and (r.get("error") not in INFRASTRUCTURE_ERRORS or attempts[r["key"]] >= 2)}
    return [t for t in tasks if task_key(t["system"], t["param"], t["record_id"]) not in final]


def run_tasks(tasks, generate_one: Callable[[dict], dict], out_path, primary_cap: int, caps: list[int],
              on_row: Callable[[int, dict], None] | None = None,
              max_failures_in_a_row: int = MAX_FAILURES_IN_A_ROW, test_run: bool = False) -> int:
    """Generate every pending task, appending one row each; returns the number of rows written.

    generate_one(task) -> outcome. An exception becomes a failed row that records only the exception type.
    max_failures_in_a_row failed rows in a row stop the run (a broken environment, not a bad record), so a
    session is not spent writing hundreds of failures; a rerun retries them.
    """
    out_path = Path(out_path)
    repair_tail(out_path)
    todo = pending_tasks(tasks, read_rows(out_path), test_run)
    written, streak = 0, 0
    with out_path.open("a", encoding="utf-8", newline="\n") as handle:
        for task in todo:
            started = time.perf_counter()
            try:
                outcome = generate_one(task)
            except Exception as exc:
                outcome = {"error": type(exc).__name__, "seconds": time.perf_counter() - started}
            row = make_row(task, outcome, primary_cap, caps)
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            written += 1
            if on_row:
                on_row(written, row)
            streak = streak + 1 if row["status"] == "failed" and row["error"] != "prompt_too_long" else 0
            if streak >= max_failures_in_a_row:
                raise RuntimeError(f"{streak} tasks failed in a row (last error: {row['error']}); stopping. "
                                   + ("Test run: these rows are final unless infrastructure faults. Stop and report."
                                      if test_run else "Fix the cause and rerun: failed rows are generated again."))
    return written


def latest_rows(rows: list[dict]) -> dict[str, dict]:
    """The last row of each key (a retried task appears twice in the file). Rows whose key is not the current
    key of their task (made with a replaced length parameter) are left out of every report and score."""
    return {r["key"]: r for r in rows if r["key"] == task_key(r["system"], r["param"], r["record_id"])}
