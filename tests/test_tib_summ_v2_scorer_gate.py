"""tib-summ-v2 scorer gate: AUROC, false-flag rate, thresholds, input validation, agreement. Synthetic scores."""
import pytest

from experiments.scripts import tib_summ_v2_scorer_gate as gate

G2 = {"scorers": ["minicheck_roberta_large", "alignscore_large"], "min_auroc": 0.85,
      "max_false_flag_rate_on_faithful_controls": 0.1, "flag_threshold": 0.5}


def controls(n=20):
    rows = []
    for i in range(n):
        rows.append({"control_id": f"v{i}", "kind": "verbatim", "label": 1})
        rows.append({"control_id": f"n{i}", "kind": "negation", "label": 0})
    return rows


def scores(scorer, faithful, unfaithful, n=20):
    return ([{"control_id": f"v{i}", "scorer": scorer, "prob": faithful(i)} for i in range(n)]
            + [{"control_id": f"n{i}", "scorer": scorer, "prob": unfaithful(i)} for i in range(n)])


def test_perfect_scorer_passes():
    rows = scores("minicheck_roberta_large", lambda i: 0.9, lambda i: 0.1)
    r = gate.evaluate(controls(), rows, G2)
    assert r["scorers"]["minicheck_roberta_large"]["status"] == "pass"
    assert r["scorers"]["minicheck_roberta_large"]["auroc"] == 1.0
    assert r["scorers"]["alignscore_large"] == {"status": "not_run"}
    assert r["valid_scorers"] == ["minicheck_roberta_large"]


def test_false_flags_above_limit_fail_despite_high_auroc():
    # 3 of 20 faithful controls fall below 0.5 (15% > 10%) while still ranking above every negative
    rows = scores("alignscore_large", lambda i: 0.4 if i < 3 else 0.9, lambda i: 0.1)
    r = gate.evaluate(controls(), rows, G2)["scorers"]["alignscore_large"]
    assert r["auroc"] == 1.0 and r["false_flag_rate"] == pytest.approx(0.15) and r["status"] == "fail"


def test_false_flags_at_limit_pass():
    rows = scores("alignscore_large", lambda i: 0.4 if i < 2 else 0.9, lambda i: 0.1)
    assert gate.evaluate(controls(), rows, G2)["scorers"]["alignscore_large"]["status"] == "pass"


def test_low_auroc_fails():
    rows = scores("alignscore_large", lambda i: 0.9, lambda i: 0.9 if i % 2 else 0.1)
    r = gate.evaluate(controls(), rows, G2)["scorers"]["alignscore_large"]
    assert r["auroc"] < 0.85 and r["status"] == "fail"


def test_by_kind_reports_share_flagged():
    rows = scores("alignscore_large", lambda i: 0.9, lambda i: 0.1)
    kinds = gate.evaluate(controls(), rows, G2)["scorers"]["alignscore_large"]["by_kind"]
    assert kinds["negation"]["share_flagged"] == 1.0 and kinds["verbatim"]["share_flagged"] == 0.0


@pytest.mark.parametrize("bad", [
    {"control_id": "zzz", "scorer": "alignscore_large", "prob": 0.5},
    {"control_id": "v0", "scorer": "alignscore_large", "prob": 1.5},
    {"control_id": "v0", "scorer": "alignscore_large", "prob": float("nan")},
])
def test_invalid_rows_rejected(bad):
    rows = scores("alignscore_large", lambda i: 0.9, lambda i: 0.1)
    with pytest.raises(ValueError):
        gate.evaluate(controls(), rows[1:] + [bad], G2)


def test_duplicate_and_partial_coverage_rejected():
    rows = scores("alignscore_large", lambda i: 0.9, lambda i: 0.1)
    with pytest.raises(ValueError, match="duplicate"):
        gate.evaluate(controls(), rows + rows[:1], G2)
    with pytest.raises(ValueError, match="scored"):
        gate.evaluate(controls(), rows[:-1], G2)


def test_scorer_outside_protocol_rejected():
    rows = scores("other", lambda i: 0.9, lambda i: 0.1)
    with pytest.raises(ValueError, match="not named"):
        gate.evaluate(controls(), rows, G2)


def test_agreement_flags_low_correlation():
    names = ["a", "b"]
    rows = []
    for i in range(10):
        rows.append({"system": "led", "record_id": str(i), "faith": {"a": i / 10, "b": i / 10}})
        rows.append({"system": "bart", "record_id": str(i), "faith": {"a": i / 10, "b": ((i * 7) % 10) / 10}})
    out = gate.scorer_agreement(rows, names, min_rho=0.5)
    assert out["led"]["rho"] == pytest.approx(1.0) and not out["led"]["scorers_disagree"]
    assert out["bart"]["scorers_disagree"]


def test_agreement_needs_two_scorers_and_skips_short_systems():
    with pytest.raises(ValueError):
        gate.scorer_agreement([], ["a"])
    out = gate.scorer_agreement([{"system": "x", "record_id": "1", "faith": {"a": 0.5, "b": 0.5}}], ["a", "b"])
    assert out["x"]["rho"] is None and not out["x"]["scorers_disagree"]
