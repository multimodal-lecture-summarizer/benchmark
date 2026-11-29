"""tib-summ-v2 dev report: parameter selection (no ROUGE), paired SD, required n. Synthetic rows."""
import json

import pytest

from experiments.scripts import tib_summ_v2_dev_report as rep
from experiments.scripts import tib_summ_v2_generate as gen

PROTOCOL = gen.load_protocol()
# Selection logic is exercised with three candidates; the frozen list is covered by the test below.
FROZEN_CANDIDATES = list(PROTOCOL["candidates"])
PROTOCOL["candidates"] = ["led", "bart", "qwen25_7b_awq"]


def test_excluded_candidate_is_neither_required_nor_reported():
    frozen = {**PROTOCOL, "candidates": FROZEN_CANDIDATES}
    rows = [r for r in full() if r["system"] != "qwen25_7b_awq"]
    rows.append(row("qwen25_7b_awq", 256, "smoke", no_eos=True))  # leftover smoke rows of the excluded model
    sel = rep.select_params(rows, frozen)
    assert sorted(sel) == ["bart", "led"] and sel["led"]["selected"] == 384
    two = rep.sample_size_check({"rougeL": 0.058}, frozen)["rougeL"]["required_n"]
    assert two < rep.sample_size_check({"rougeL": 0.058}, PROTOCOL)["rougeL"]["required_n"]  # one contrast, not two


def row(system, param, rid, underfill=False, repetition=False, no_eos=False, ok=True):
    r = {"key": gen.task_key(system, param, rid), "system": system, "param": param, "record_id": rid,
         "stratum": "short", "status": "ok" if ok else "failed", "error": None if ok else "X"}
    r["flags"] = {"no_eos": no_eos, "repetition": repetition, "underfill": underfill,
                  "truncated_tail": False, "forced_cut": False} if ok else None
    return r


def rows_for(system, rates, n=100):
    """rates: {param: (underfill_count, repetition_count)}"""
    out = []
    for param, (under, rep_) in rates.items():
        for i in range(n):
            out.append(row(system, param, f"r{i}", underfill=i < under, repetition=i < rep_))
    return out


def full(**overrides):
    base = {"led": {0: (40, 0), 256: (20, 2), 384: (5, 2)},
            "bart": {0: (30, 0), 256: (30, 0), 384: (30, 0)},
            "qwen25_7b_awq": {256: (50, 0), 320: (10, 1), 384: (10, 1)}}
    base.update(overrides)
    return [r for system, rates in base.items() for r in rows_for(system, rates)]


def test_lowest_underfill_within_repetition_limit():
    sel = rep.select_params(full(), PROTOCOL)
    assert sel["led"]["selected"] == 384            # 5% underfill, repetition 2% <= 3%
    assert sel["qwen25_7b_awq"]["selected"] == 320   # tie on underfill 10%: smaller value


def test_margin_reports_the_gap_and_headroom_in_records():
    margin = rep.select_params(full(), PROTOCOL)["led"]["margin"]  # 384: 5 underfill, 2 rep; runner-up 256: 20 underfill
    assert margin["underfill_gap_records"] == pytest.approx(15.0)
    assert margin["repetition_headroom_records"] == pytest.approx(1.0)   # limit 3 of 100 minus 2


def test_protocol_seals_the_grid_subset():
    import hashlib
    split = json.loads((gen.ROOT / "experiments/registry/protocols/tib-summ-v2/split.json").read_text(encoding="utf-8"))
    records = [{"record_id": r, "stratum": split["strata"][r]} for r in split["dev_ids"]]
    tuned = PROTOCOL["tuned_on_dev"]
    subset = gen.grid_subset(records, tuned["grid_records"], tuned["grid_subset"]["seed"])
    ids = "\n".join(sorted(r["record_id"] for r in subset))
    assert tuned["grid_records"] == 120 == len(subset) == len(split["dev_ids"])
    # the grid already covers every dev record, so there is no separate rest phase
    assert gen.phase_tasks("rest", records, PROTOCOL, "led", selected=256, grid_n=tuned["grid_records"]) == []
    assert hashlib.sha256(ids.encode("utf-8")).hexdigest() == tuned["grid_subset"]["ids_sha256"]


def test_the_protocols_recorded_parameters_override_the_dev_report(tmp_path):
    path = tmp_path / "dev_selection.json"
    path.write_text(json.dumps({"selection": {"led": {"selected": 384}, "bart": {"selected": 0}}}), encoding="utf-8")
    assert rep.selected_parameters({"selected_parameters": {"led": 384, "bart": 384}}, path) == {"led": 384, "bart": 384}
    assert rep.selected_parameters({}, path) == {"led": 384, "bart": 0}
    assert gen.load_protocol()["selected_parameters"] == {"led": 384, "bart": 384}


def test_tie_goes_to_the_smaller_value():
    assert rep.select_params(full(), PROTOCOL)["bart"]["selected"] == 0


def test_value_over_repetition_limit_is_excluded_even_with_least_underfill():
    sel = rep.select_params(full(led={0: (40, 0), 256: (20, 2), 384: (0, 5)}), PROTOCOL)
    assert sel["led"]["selected"] == 256


def test_no_eligible_value_gives_no_selection():
    sel = rep.select_params(full(led={0: (40, 9), 256: (20, 9), 384: (5, 9)}), PROTOCOL)
    assert sel["led"]["selected"] is None and "repetition" in sel["led"]["reason"]


def test_incomplete_grid_gives_no_selection():
    sel = rep.select_params(full(led={0: (40, 0)}), PROTOCOL)
    assert sel["led"]["selected"] is None and sel["led"]["reason"] == "grid not fully run"


def test_selection_stays_on_the_common_records_after_the_rest_phase():
    rows = full()
    rows += [row("led", 384, f"extra{i}", underfill=True) for i in range(80)]  # rest phase: chosen value only
    sel = rep.select_params(rows, PROTOCOL)
    assert sel["led"]["selected"] == 384 and sel["led"]["values"]["384"]["n"] == 100
    assert sel["led"]["values"]["384"]["underfill"] == pytest.approx(0.05)


def score(system, param, rid, rouge, faith):
    return {"system": system, "param": param, "record_id": rid, "status": "ok", "rougeL": rouge,
            "faith": {"a": faith, "b": faith}}


def test_sd_by_metric_takes_the_largest_pair_at_the_selected_params():
    rows = []
    for i in range(10):
        rows += [score("led", 384, f"r{i}", 0.30 + 0.01 * (i % 2), 0.5), score("bart", 0, f"r{i}", 0.30, 0.5),
                 score("qwen25_7b_awq", 260, f"r{i}", 0.30 + 0.05 * (i % 2), 0.5 + 0.1 * (i % 2)),
                 score("led", 256, f"r{i}", 0.9, 0.9)]  # not the selected value: ignored
    out = rep.sd_by_metric(rows, {"led": 384, "bart": 0, "qwen25_7b_awq": 260}, ["a", "b"])
    assert out["max_sd"]["rougeL"] == pytest.approx(0.05 * 0.5270463, rel=1e-4)
    assert out["max_sd"]["faithfulness"] == pytest.approx(0.1 * 0.5270463, rel=1e-4)
    assert all(set(d) == {"n", "sd"} for group in out["pairs"].values() for d in group.values())  # no mean differences
    with pytest.raises(ValueError):
        rep.sd_by_metric(rows, {"led": 384}, ["a", "b"])


def test_failed_rows_count_in_the_denominator():
    rows = rows_for("led", {0: (0, 0), 256: (0, 0), 384: (0, 0)}, n=100)
    rows = [r if not (r["param"] == 384 and r["record_id"] in {f"r{i}" for i in range(30)})
            else row("led", 384, r["record_id"], ok=False) for r in rows]
    rows += rows_for("bart", {0: (0, 0), 256: (0, 0), 384: (0, 0)}) + \
        rows_for("qwen25_7b_awq", {256: (0, 0), 320: (0, 0), 384: (0, 0)})
    sel = rep.select_params(rows, PROTOCOL)
    assert sel["led"]["values"]["384"]["failed"] == 0.3 and sel["led"]["selected"] == 0


def test_retried_row_uses_the_latest():
    rows = full()
    rows.append(row("led", 384, "r0", underfill=True))  # replaces r0 (was underfilled for 384: i<5 -> True already)
    rows.append(row("led", 384, "r1", underfill=False))
    assert rep.select_params(rows, PROTOCOL)["led"]["values"]["384"]["underfill"] == pytest.approx(0.04)


def test_paired_sd():
    a = {f"r{i}": float(i % 3) for i in range(9)}
    b = {f"r{i}": 0.0 for i in range(9)}
    out = rep.paired_sd(a, b)
    assert out["n"] == 9 and out["mean_diff"] == pytest.approx(1.0) and out["sd"] == pytest.approx(0.8660254, rel=1e-5)
    with pytest.raises(ValueError):
        rep.paired_sd({"a": 1.0}, {"a": 2.0})


def test_required_n_reproduces_the_protocol_basis():
    assert rep.required_n(0.058, 0.01) == pytest.approx(320, abs=5)       # ROUGE-L, delta_q 0.01
    assert rep.required_n(0.255, 0.05) == pytest.approx(250, abs=5)       # faithfulness, delta_f 0.05


def test_sample_size_check_flags_insufficient_n():
    out = rep.sample_size_check({"rougeL": 0.08, "faithfulness": 0.2}, PROTOCOL)
    assert out["rougeL"]["required_n"] > 400 and out["rougeL"]["sufficient"] is False
    assert out["faithfulness"]["sufficient"] is True
