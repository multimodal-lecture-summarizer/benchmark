"""tib-summ-v2 decision rule on synthetic score rows: each branch of the frozen rule, no real scores."""
import copy
import json
import math
import random

import pytest

from experiments.scripts import tib_summ_v2_rule as rule

PROTOCOL = json.loads(rule.PROTOCOL.read_text(encoding="utf-8"))
# The rule's logic is exercised with three candidates (ties, several rivals); the frozen protocol's own
# candidate list is covered by test_rule_with_the_frozen_candidates.
FROZEN_CANDIDATES = list(PROTOCOL["candidates"])
PROTOCOL["candidates"] = ["led", "bart", "qwen25_7b_awq"]
SCORERS = PROTOCOL["gates"]["g2_scorer_validity"]["scorers"]
IDS = [f"dev:{s}-{n:02d}" for s in rule.STRATA for n in range(40)]
STRATUM = {i: i.split(":")[1].split("-")[0] for i in IDS}
SYSTEMS = PROTOCOL["candidates"] + PROTOCOL["controls"]
REQUIRED = PROTOCOL["candidates"] + [PROTOCOL["gates"]["floor"]["control"]]
B = 400  # bootstrap resamples: enough for the synthetic effects below, fast in tests

BASE = {"led": 0.20, "bart": 0.20, "qwen25_7b_awq": 0.20, "lead3": 0.12, "lexrank": 0.14}
COST = {"led": 10.0, "bart": 10.0, "qwen25_7b_awq": 10.0, "lead3": 0.1, "lexrank": 0.1}


def protocol(valid=SCORERS):
    p = copy.deepcopy(PROTOCOL)
    p["valid_scorers"] = list(valid)
    return p


def build(rouge=None, faith=None, cost=None, failed=None, flagged=None):
    """rouge/faith/cost: system -> offset or value; failed/flagged: system -> fraction of rows."""
    rouge, faith, cost = rouge or {}, faith or {}, cost or {}
    failed, flagged = failed or {}, flagged or {}
    rng = random.Random(7)
    shared = {i: rng.gauss(0.0, 0.03) for i in IDS}  # record difficulty, shared by every system (paired design)
    rows = []
    for system in SYSTEMS:
        n_failed = round(failed.get(system, 0.0) * len(IDS))
        n_flagged = round(flagged.get(system, 0.0) * len(IDS))
        for k, record_id in enumerate(IDS):
            ok = k >= n_failed
            own = rng.gauss(0.0, 0.01)
            f = {s: 0.80 + faith.get(system, {}).get(s, 0.0) + rng.gauss(0.0, 0.02) for s in SCORERS}
            rows.append({
                "record_id": record_id, "system": system, "stratum": STRATUM[record_id],
                "status": "ok" if ok else "failed",
                "flags": {"no_eos": ok and k < n_failed + n_flagged, "repetition": False, "underfill": False},
                "rougeL": BASE[system] + rouge.get(system, 0.0) + shared[record_id] + own if ok else None,
                "faith": f if ok else {},
                "gpu_seconds": cost.get(system, COST[system]) if ok else None,
            })
    return rows


def decide(rows, valid=SCORERS):
    return rule.decide(rows, protocol(valid), resamples=B)


def test_rule_with_the_frozen_candidates():
    assert FROZEN_CANDIDATES == ["led", "bart"]
    p = protocol()
    p["candidates"] = list(FROZEN_CANDIDATES)
    rows = [r for r in build(rouge={"bart": 0.05}) if r["system"] != "qwen25_7b_awq"]
    result = rule.decide(rows, p, resamples=B)
    assert result["label"] == "switch:bart" and list(result["trace"]["g4"]["contrasts"]) == ["led"]
    tie = [r for r in build() if r["system"] != "qwen25_7b_awq"]
    assert rule.decide(tie, p, resamples=B)["label"] == "keep:led"


# --- G4 quality ---------------------------------------------------------------------------------------------

def test_clear_quality_winner_switches():
    result = decide(build(rouge={"qwen25_7b_awq": 0.05}))
    assert result["label"] == "switch:qwen25_7b_awq"
    assert result["trace"]["g4"]["leader"] == "qwen25_7b_awq"
    assert result["trace"]["floor"]["pass"]


def test_incumbent_winner_is_keep_led():
    assert decide(build(rouge={"led": 0.05}))["label"] == "keep:led"


def test_gain_below_margin_is_a_tie_even_when_significant():
    result = decide(build(rouge={"qwen25_7b_awq": 0.006}))
    for rival, c in result["trace"]["g4"]["contrasts"].items():
        assert c["p_holm"] <= PROTOCOL["statistics"]["alpha"] and c["low"] > 0  # significant ...
        assert c["mean"] < PROTOCOL["gates"]["g4_quality"]["margin_delta_q"]  # ... but under delta_q
    assert not any(result["trace"]["g4"]["beaten"].values())
    assert result["label"] == "keep:led"  # tie, no faithfulness/cost break, incumbent in the tie


def test_gain_above_margin_but_not_significant_is_a_tie():
    rows = build()
    qwen = [r for r in rows if r["system"] == "qwen25_7b_awq"]
    for k, row in enumerate(qwen):  # +0.215 / -0.185 alternating: mean gain exactly +0.015, SE ~0.018
        row["rougeL"] += 0.215 if k % 2 == 0 else -0.185
    result = decide(rows)
    g4 = result["trace"]["g4"]
    assert g4["leader"] == "qwen25_7b_awq"
    assert any(c["low"] <= 0 or c["p_holm"] > PROTOCOL["statistics"]["alpha"] for c in g4["contrasts"].values())
    assert not all(g4["beaten"].values())
    assert result["label"] != "switch:qwen25_7b_awq"


def test_single_survivor_wins_g4_and_only_meets_the_floor():
    result = decide(build(rouge={"bart": 0.05}, failed={"led": 0.05, "qwen25_7b_awq": 0.05}))
    assert result["trace"]["g4"]["survivors"] == ["bart"]
    assert result["trace"]["g4"]["contrasts"] == {}
    assert result["label"] == "switch:bart"


def test_leader_is_ranked_on_complete_cases():
    rows = build(rouge={"qwen25_7b_awq": 0.05})
    # LED fails on one record (G1-legal: 1/120 < 1%); the contrast pairs only the 119 records both scored.
    for row in rows:
        if row["system"] == "led" and row["record_id"] == IDS[0]:
            row.update(status="failed", rougeL=None, faith={}, gpu_seconds=None)
    result = decide(rows)
    assert result["trace"]["g4"]["contrasts"]["led"]["n"] == len(IDS) - 1
    assert result["label"] == "switch:qwen25_7b_awq"


# --- G1 reliability -----------------------------------------------------------------------------------------

def test_g1_unreliable_candidate_is_excluded_even_if_best():
    result = decide(build(rouge={"qwen25_7b_awq": 0.08, "led": 0.04}, failed={"qwen25_7b_awq": 0.05}))
    assert not result["trace"]["g1"]["qwen25_7b_awq"]["pass"]
    assert result["trace"]["g1"]["qwen25_7b_awq"]["exceeded"] == ["failed"]
    assert result["label"] == "keep:led"


def test_g1_flag_rate_counts_failed_rows_in_denominator():
    rows = build(failed={"bart": 0.05}, flagged={"bart": 0.05})  # 6 failed + 6 flagged of 120
    table, _ = rule._index(rows, REQUIRED, SCORERS)
    g1 = rule.reliability(table, "bart", PROTOCOL["gates"]["g1_reliability_max_rate"])
    assert g1["rates"]["failed"] == pytest.approx(6 / 120)
    assert g1["rates"]["no_eos"] == pytest.approx(6 / 120)  # not 6/114: failed rows stay in the denominator


def test_every_candidate_failing_g1_is_inconclusive():
    failed = {c: 0.05 for c in PROTOCOL["candidates"]}
    assert decide(build(failed=failed))["label"] == "inconclusive"


# --- G2 / G3 faithfulness -----------------------------------------------------------------------------------

def test_no_valid_scorer_keeps_incumbent_with_flag():
    result = decide(build(rouge={"qwen25_7b_awq": 0.08}), valid=[])
    assert result["trace"]["g2"]["flag"] == "faithfulness_unassessed"
    assert result["label"] == "keep:led"


def test_no_valid_scorer_and_incumbent_unreliable_is_inconclusive():
    assert decide(build(failed={"led": 0.05}), valid=[])["label"] == "inconclusive"


def test_g3_drops_candidate_less_faithful_on_every_scorer():
    worse = {s: -0.15 for s in SCORERS}
    result = decide(build(rouge={"qwen25_7b_awq": 0.08, "led": 0.04}, faith={"qwen25_7b_awq": worse}))
    assert all(v["fail"] for v in result["trace"]["g3"]["qwen25_7b_awq"].values())
    assert "qwen25_7b_awq" not in result["trace"]["g4"]["survivors"]
    assert result["label"] == "keep:led"


def test_g3_keeps_candidate_when_scorers_disagree():
    split = {SCORERS[0]: -0.15, SCORERS[1]: 0.0}
    result = decide(build(rouge={"qwen25_7b_awq": 0.08}, faith={"qwen25_7b_awq": split}))
    assert "qwen25_7b_awq" in result["trace"]["g4"]["survivors"]
    assert result["label"] == "switch:qwen25_7b_awq"


def test_g3_with_one_valid_scorer_uses_only_that_scorer():
    worse_on_first = {SCORERS[0]: -0.15, SCORERS[1]: 0.0}
    result = decide(build(rouge={"qwen25_7b_awq": 0.08}, faith={"qwen25_7b_awq": worse_on_first}),
                    valid=[SCORERS[0]])
    assert "qwen25_7b_awq" not in result["trace"]["g4"]["survivors"]


# --- tie-break ----------------------------------------------------------------------------------------------

def test_tie_broken_by_faithfulness():
    # Between delta_f/2 (0.025) and delta_f (0.05): rivals survive G3, but bart wins the faithfulness tie-break.
    better = {s: 0.035 for s in SCORERS}
    result = decide(build(rouge={"bart": 0.003}, faith={"bart": better}))
    assert result["trace"]["tie_break"]["by"] == "faithfulness"
    assert result["label"] == "switch:bart"


def test_faithfulness_tie_break_needs_every_valid_scorer():
    one_scorer = {SCORERS[0]: 0.035, SCORERS[1]: 0.0}
    result = decide(build(rouge={"bart": 0.003}, faith={"bart": one_scorer}))
    assert result["trace"]["tie_break"]["by"] != "faithfulness"


def test_tie_broken_by_cost():
    result = decide(build(cost={"bart": 2.0}))
    assert result["trace"]["tie_break"] == {"by": "cost", "chosen": "bart"}
    assert result["label"] == "switch:bart"


def test_cost_needs_more_than_the_ratio():
    ratio = PROTOCOL["gates"]["cost_margin_ratio"]
    result = decide(build(cost={"bart": COST["led"] / ratio}))  # others exactly ratio x: not strictly more
    assert result["trace"]["tie_break"]["by"] != "cost"


def test_tie_without_break_keeps_incumbent():
    result = decide(build())
    assert result["trace"]["tie_break"] == {"by": "incumbent", "chosen": "led"}
    assert result["label"] == "keep:led"


def test_tie_without_incumbent_is_inconclusive():
    result = decide(build(failed={"led": 0.05}))
    assert result["trace"]["tie_break"] == {"by": "none"}
    assert result["label"] == "inconclusive"


# --- floor --------------------------------------------------------------------------------------------------

def test_floor_against_lead3_blocks_weak_winner():
    rows = build(rouge={"qwen25_7b_awq": 0.05, "lead3": 0.12})  # winner 0.25 vs lead3 0.24: under the 0.02 floor
    result = decide(rows)
    assert result["trace"]["floor"]["pass"] is False
    assert result["label"] == "inconclusive"


# --- input contract -----------------------------------------------------------------------------------------

def test_unfinished_protocol_is_rejected():
    p = copy.deepcopy(PROTOCOL)
    p["valid_scorers"] = None
    with pytest.raises(ValueError, match="valid_scorers"):
        rule.decide(build(), p, resamples=B)


def test_undeclared_scorer_is_rejected():
    with pytest.raises(ValueError, match="does not declare"):
        decide(build(), valid=["bleurt"])


def test_missing_system_duplicate_and_uneven_record_sets_are_rejected():
    rows = build()
    with pytest.raises(ValueError, match="no rows"):
        decide([r for r in rows if r["system"] != "bart"])
    with pytest.raises(ValueError, match="duplicate"):
        decide(rows + rows[:1])
    dropped = [r for r in rows if not (r["system"] == "qwen25_7b_awq" and r["record_id"] == IDS[0])]
    with pytest.raises(ValueError, match="same record set"):
        decide(dropped)


@pytest.mark.parametrize("field, value", [("rougeL", math.nan), ("rougeL", None), ("gpu_seconds", math.inf),
                                          ("flags", {}), ("faith", {})])
def test_bad_ok_row_is_rejected(field, value):
    rows = build()
    next(r for r in rows if r["system"] == "bart")[field] = value
    with pytest.raises(ValueError, match="flags|non-finite"):
        decide(rows)


def test_inconsistent_stratum_is_rejected():
    rows = build()
    row = next(r for r in rows if r["system"] == "bart")
    row["stratum"] = "long" if row["stratum"] != "long" else "short"
    with pytest.raises(ValueError, match="inconsistent strata"):
        decide(rows)


def test_protocol_declares_every_threshold_the_rule_reads():
    gates, stats = PROTOCOL["gates"], PROTOCOL["statistics"]
    assert set(gates["g1_reliability_max_rate"]) == {"failed", *rule.RELIABILITY_FLAGS}
    for value in (gates["g3_faithfulness_noninferiority"]["margin_delta_f"], gates["g4_quality"]["margin_delta_q"],
                  gates["cost_margin_ratio"], gates["floor"]["min_rougeL_advantage"],
                  stats["confidence_level"], stats["alpha"]):
        assert isinstance(value, (int, float)) and value > 0
    assert isinstance(stats["resamples"], int) and isinstance(stats["seed"], int)
    assert PROTOCOL["incumbent"] in PROTOCOL["candidates"]
    assert gates["floor"]["control"] in PROTOCOL["controls"]
