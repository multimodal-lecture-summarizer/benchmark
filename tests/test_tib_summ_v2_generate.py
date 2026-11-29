"""tib-summ-v2 generation: map-reduce, rows, resume, controls, prompt. Fake generators, no model."""
import json

import pytest

from experiments.scripts import tib_summ_v2_generate as gen

PROTOCOL = gen.load_protocol()
PRIMARY, CAPS = gen.word_caps(PROTOCOL)


def encode(text):
    return [ord(c) % 50 + 1 for c in text]


def test_caps_come_from_the_protocol():
    assert PRIMARY == 240 and CAPS == [120, 240, 350]


def test_grid_values():
    assert gen.grid_values(PROTOCOL, "led") == [0, 256, 384]
    assert gen.grid_values(PROTOCOL, "qwen25_7b_awq") == [256, 320, 384]
    assert gen.grid_values(PROTOCOL, "lead3") == [None]


def test_qwen_messages_fill_target_and_survive_braces():
    messages = gen.qwen_messages("a {brace} source", 260)
    assert messages[0]["role"] == "system" and "about 260 words" in messages[1]["content"]
    assert messages[1]["content"].endswith("a {brace} source")


def test_direct_path_single_final_call():
    calls = []

    def generate(ids, budget):
        calls.append((len(ids), budget))
        return "Final note.", True

    text, hit = gen.map_reduce(list(range(10)), encode, generate, payload_cap=100, map_tokens=8, reduce_tokens=8,
                               final_tokens=64)
    assert (text, hit) == ("Final note.", True) and calls == [(10, 64)]


def test_map_reduce_budgets_and_reduction():
    calls = []

    def generate(ids, budget):
        calls.append(budget)
        return "n" * 20, False

    text, hit = gen.map_reduce(list(range(250)), encode, generate, payload_cap=100, map_tokens=8, reduce_tokens=4,
                               final_tokens=64)
    assert calls[:3] == [8, 8, 8] and calls[-1] == 64 and 4 in calls and hit is False and text == "n" * 20


def test_empty_source_and_stuck_reduction_fail():
    with pytest.raises(ValueError):
        gen.map_reduce([], encode, lambda i, b: ("x", False), 10, 1, 1, 1)
    with pytest.raises(ValueError, match="empty generated"):
        gen.map_reduce([1, 2], encode, lambda i, b: ("  ", False), 10, 1, 1, 1)


def task(system="led", param=0, rid="train:1", stratum="short"):
    return {"system": system, "param": param, "record_id": rid, "stratum": stratum}


def test_make_row_ok_has_caps_flags_and_hash():
    raw = " ".join(["Alpha beta gamma delta."] * 30)
    row = gen.make_row(task(), {"raw": raw, "hit_budget": False, "seconds": 2.5}, PRIMARY, CAPS)
    assert row["status"] == "ok" and set(row["delivered"]) == {"120", "240", "350"}
    assert row["flags"]["repetition"] is True and row["flags"]["no_eos"] is False
    assert row["gpu_seconds"] == 2.5 and len(row["raw_sha256"]) == 64
    assert len(row["delivered"]["120"].split()) <= 120


def test_make_row_no_eos_and_underfill_flags():
    row = gen.make_row(task(), {"raw": "A short summary.", "hit_budget": True, "seconds": 1}, PRIMARY, CAPS)
    assert row["flags"]["no_eos"] and row["flags"]["underfill"]


def test_make_row_failed_for_error_and_empty_output():
    for outcome in ({"error": "OutOfMemoryError", "seconds": 1}, {"raw": "   ", "seconds": 1}):
        row = gen.make_row(task(), outcome, PRIMARY, CAPS)
        assert row["status"] == "failed" and row["delivered"] is None and row["flags"] is None


def test_run_tasks_resumes_and_retries_only_failures(tmp_path):
    out = tmp_path / "rows.jsonl"
    tasks = [task(rid=f"train:{i}") for i in range(3)]
    seen = []

    def flaky(t):
        seen.append(t["record_id"])
        if t["record_id"] == "train:1" and seen.count("train:1") == 1:
            raise RuntimeError("secret text must not be stored")
        return {"raw": "One sentence here. " * 40, "hit_budget": False, "seconds": 1}

    assert gen.run_tasks(tasks, flaky, out, PRIMARY, CAPS) == 3
    first = gen.read_rows(out)
    assert [r["status"] for r in first] == ["ok", "failed", "ok"] and first[1]["error"] == "RuntimeError"
    assert "secret" not in out.read_text()
    assert gen.run_tasks(tasks, flaky, out, PRIMARY, CAPS) == 1  # only the failed one
    latest = gen.latest_rows(gen.read_rows(out))
    assert {r["status"] for r in latest.values()} == {"ok"} and len(latest) == 3


def test_failures_in_a_row_stop_the_run_and_are_retried_later(tmp_path):
    out = tmp_path / "rows.jsonl"
    tasks = [task(rid=f"train:{i}") for i in range(10)]

    def broken(t):
        raise AttributeError("environment problem")

    with pytest.raises(RuntimeError, match="3 tasks failed in a row.*AttributeError"):
        gen.run_tasks(tasks, broken, out, PRIMARY, CAPS)
    assert len(gen.read_rows(out)) == 3 and len(gen.pending_tasks(tasks, gen.read_rows(out))) == 10


def test_long_prompts_and_scattered_failures_do_not_stop_the_run(tmp_path):
    tasks = [task(rid=f"train:{i}") for i in range(8)]

    def mostly_too_long(t):
        return {"error": "prompt_too_long"}

    assert gen.run_tasks(tasks, mostly_too_long, tmp_path / "a.jsonl", PRIMARY, CAPS) == 8

    def every_third_fails(t):
        if int(t["record_id"].split(":")[1]) % 3 == 0:
            raise ValueError("x")
        return {"raw": "A sentence here. " * 30, "seconds": 1}

    assert gen.run_tasks(tasks, every_third_fails, tmp_path / "b.jsonl", PRIMARY, CAPS) == 8


def test_rows_from_the_replaced_qwen_knob_are_not_done_and_not_reported():
    new = task(system="qwen25_7b_awq", param=320)
    old_row = {"key": "qwen25_7b_awq|320|train:1", "system": "qwen25_7b_awq", "param": 320, "record_id": "train:1",
               "status": "ok"}  # made when 320 meant the prompt's target word count
    assert gen.pending_tasks([new], [old_row]) == [new]
    assert gen.latest_rows([old_row]) == {}
    fresh = gen.make_row(new, {"raw": "Words in a sentence. " * 60, "seconds": 1}, PRIMARY, CAPS)
    assert fresh["key"] == "qwen25_7b_awq|min_tokens=320|train:1" and list(gen.latest_rows([old_row, fresh])) == [fresh["key"]]
    assert gen.task_key("led", 384, "train:1") == "led|384|train:1"  # led/bart keys unchanged: their runs resume
    assert PROTOCOL["profiles"]["qwen25_7b_awq"]["prompt_target_words"] == 320


def test_test_run_keeps_model_failures_and_retries_an_out_of_memory_row_once(tmp_path):
    out = tmp_path / "rows.jsonl"
    tasks = [task(rid=f"train:{i}") for i in range(3)]
    calls = []

    class OutOfMemoryError(Exception):
        pass

    def flaky(t):
        calls.append(t["record_id"])
        if t["record_id"] == "train:0":
            raise ValueError("model produced nothing")
        if t["record_id"] == "train:1":
            raise OutOfMemoryError()
        return {"raw": "A sentence here. " * 30, "seconds": 1}

    assert gen.run_tasks(tasks, flaky, out, PRIMARY, CAPS, test_run=True) == 3
    assert gen.run_tasks(tasks, flaky, out, PRIMARY, CAPS, test_run=True) == 1  # only the infrastructure row, once
    assert gen.run_tasks(tasks, flaky, out, PRIMARY, CAPS, test_run=True) == 0
    assert calls == ["train:0", "train:1", "train:2", "train:1"]
    assert len(gen.read_rows(out)) == 4 and len(gen.latest_rows(gen.read_rows(out))) == 3  # both attempts kept
    assert len(gen.pending_tasks(tasks, gen.read_rows(out))) == 2  # the dev policy would retry both failures


def test_a_task_without_a_row_is_still_pending_in_a_test_run():
    assert gen.pending_tasks([task()], [], test_run=True) == [task()]


def test_split_records_are_refused_when_the_ids_do_not_match_the_sealed_hash():
    ids = ["train:1", "train:2"]
    split = {"test_ids": ids, "dev_ids": ["train:3"], "strata": {i: "short" for i in ids + ["train:3"]}}
    protocol = {"split": {"test_ids_sha256": gen.sha256_text("\n".join(ids)), "dev_ids_sha256": "0" * 64}}
    assert [r["record_id"] for r in gen.split_records(split, protocol, "test")] == ids
    with pytest.raises(ValueError, match="sealed"):
        gen.split_records({**split, "test_ids": ids + ["train:9"]}, protocol, "test")
    with pytest.raises(ValueError, match="sealed"):
        gen.split_records(split, protocol, "dev")
    with pytest.raises(ValueError, match="unknown ID set"):
        gen.split_records(split, protocol, "train")


def test_test_tasks_need_a_locked_protocol_and_use_the_selected_parameters():
    records = dev_records(8)  # synthetic IDs: no test record is read here
    locked = {**PROTOCOL, "state": gen.TEST_STATE}
    assert {t["param"] for t in gen.test_tasks(records, locked, "led")} == {384}
    assert {t["param"] for t in gen.test_tasks(records, locked, "bart")} == {384}
    assert {t["param"] for t in gen.test_tasks(records, locked, "lead3")} == {None}
    assert len(gen.test_tasks(records, locked, "lexrank")) == 8
    with pytest.raises(ValueError, match="not a candidate"):
        gen.test_tasks(records, locked, "qwen25_7b_awq")
    with pytest.raises(ValueError, match="locked"):
        gen.test_tasks(records, {**PROTOCOL, "state": "v1_params_selected"}, "led")


def test_notebook_test_mode_is_guarded():
    from experiments.scripts import build_tib_summ_v2_generate_notebook as build
    source = "\n".join(c.source for c in build.build_notebook().cells if c.cell_type == "code")
    for guard in ("assert IN_COLAB", "assert not SMOKE and SMOKE_PARAMS is None", "PROTOCOL.get(\"state\") == gen.TEST_STATE",
                  "gen.split_records(SPLIT, PROTOCOL, \"test\")", "preflight failed", "test_run=TEST"):
        assert guard in source, guard


def test_prompt_too_long_is_final():
    rows = [gen.make_row(task(), {"error": "prompt_too_long"}, PRIMARY, CAPS)]
    assert gen.pending_tasks([task()], rows) == []


def test_torn_last_line_is_ignored(tmp_path):
    path = tmp_path / "rows.jsonl"
    good = gen.make_row(task(), {"raw": "Text here. " * 30, "seconds": 1}, PRIMARY, CAPS)
    path.write_text(json.dumps(good) + "\n" + '{"key": "torn', encoding="utf-8")
    assert len(gen.read_rows(path)) == 1


def test_appending_after_a_torn_line_keeps_every_later_row(tmp_path):
    path = tmp_path / "rows.jsonl"
    good = gen.make_row(task(rid="train:0"), {"raw": "Text here. " * 30, "seconds": 1}, PRIMARY, CAPS)
    path.write_text(json.dumps(good) + "\n" + '{"key": "torn', encoding="utf-8")
    tasks = [task(rid=f"train:{i}") for i in range(3)]
    ok = lambda t: {"raw": "Another sentence here. " * 30, "hit_budget": False, "seconds": 1}
    assert gen.run_tasks(tasks, ok, path, PRIMARY, CAPS) == 2
    assert {r["record_id"] for r in gen.read_rows(path)} == {"train:0", "train:1", "train:2"}
    assert gen.run_tasks(tasks, ok, path, PRIMARY, CAPS) == 0


def test_a_bad_line_in_the_middle_is_an_error(tmp_path):
    path = tmp_path / "rows.jsonl"
    good = json.dumps(gen.make_row(task(), {"raw": "Text here. " * 30, "seconds": 1}, PRIMARY, CAPS))
    path.write_text(good + "\nnot json\n" + good + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 2"):
        gen.read_rows(path)


def test_unicode_line_separators_inside_a_row_do_not_split_it(tmp_path):
    path = tmp_path / "rows.jsonl"
    odd = "First sentence here. Second one. Third.\u0085 " * 20
    tasks = [task(rid=f"train:{i}") for i in range(2)]
    gen.run_tasks(tasks, lambda t: {"raw": odd, "hit_budget": False, "seconds": 1}, path, PRIMARY, CAPS)
    assert len(gen.read_rows(path)) == 2 and gen.pending_tasks(tasks, gen.read_rows(path)) == []


def test_controls_give_a_raw_per_cap_and_valid_rows():
    source = " ".join(f"Sentence number {i} talks about steel rods and rolling mills in detail today." for i in range(80))
    for system in gen.CONTROLS:
        outcome = gen.control_outcome(system, source, CAPS)
        assert set(outcome["raw_by_cap"]) == set(CAPS)
        row = gen.make_row(task(system=system, param=None), outcome, PRIMARY, CAPS)
        assert row["status"] == "ok" and row["flags"]["no_eos"] is False
        assert len(row["delivered"]["120"].split()) <= 120


def dev_records(n=120):
    strata = ["short"] * (n // 4) + ["medium"] * (n // 2) + ["long"] * (n - n // 4 - n // 2)
    return [{"record_id": f"train:{i}", "stratum": s} for i, s in enumerate(strata)]


def test_grid_subset_is_proportional_deterministic_and_seed_dependent():
    records = dev_records()
    subset = gen.grid_subset(records, 40, seed=1)
    counts = {s: sum(1 for r in subset if r["stratum"] == s) for s in ("short", "medium", "long")}
    assert len(subset) == 40 and counts == {"short": 10, "medium": 20, "long": 10}
    assert subset == gen.grid_subset(records, 40, seed=1)
    assert subset != gen.grid_subset(records, 40, seed=2)


def test_phase_tasks_grid_rest_all_and_controls():
    records = dev_records()
    grid = gen.phase_tasks("grid", records, PROTOCOL, "led")
    assert len(grid) == 40 * 3 and {t["param"] for t in grid} == {0, 256, 384}
    rest = gen.phase_tasks("rest", records, PROTOCOL, "led", selected=256)
    assert len(rest) == 80 and {t["param"] for t in rest} == {256}
    assert not {t["record_id"] for t in rest} & {t["record_id"] for t in grid}
    assert len(gen.phase_tasks("all", records, PROTOCOL, "bart")) == 360
    assert len(gen.phase_tasks("controls", records, PROTOCOL, "lead3")) == 120
    assert gen.phase_tasks("grid", records, PROTOCOL, "lexrank") == []
    assert gen.phase_tasks("controls", records, PROTOCOL, "led") == []
    with pytest.raises(ValueError):
        gen.phase_tasks("rest", records, PROTOCOL, "led")
    with pytest.raises(ValueError):
        gen.phase_tasks("bogus", records, PROTOCOL, "led")


def test_protocol_declares_the_profiles_the_code_runs():
    qwen = PROTOCOL["profiles"]["qwen25_7b_awq"]
    assert qwen["prompt_sha256"] == gen.QWEN_PROMPT_SHA256
    assert qwen["prompt_system"] == gen.QWEN_SYSTEM_PROMPT and qwen["prompt_user_template"] == gen.QWEN_USER_TEMPLATE
    bart = PROTOCOL["profiles"]["bart"]
    assert bart["checkpoint"] == "facebook/bart-large-cnn" and bart["encoder_cap"] == 1024
    assert PROTOCOL["profiles"]["led"]["encoder_cap"] == 4096
    from experiments.scripts import build_tib_summ_v2_generate_notebook as build
    for system in ("led", "bart"):
        assert PROTOCOL["profiles"][system]["runtime"] == build.SEQ2SEQ_PIN
    assert build.TRANSFORMERS_PIN in PROTOCOL["profiles"]["qwen25_7b_awq"]["engine"]
    app_requirements = (gen.ROOT.parent / "multimodal-lecture-summarizer/ai_workers/requirements.txt").read_text()
    assert build.SEQ2SEQ_PIN in app_requirements  # the benchmark runs LED on the application's version


def test_control_outcome_rejects_unknown_system():
    with pytest.raises(ValueError):
        gen.control_raw("led", "x. y.", 10)
