"""tib-summ-v2 score rows: claim export, faithfulness aggregation, rule-shaped rows. Fake ROUGE, no model."""
import pytest

from experiments.scripts import tib_summ_v2_score_rows as sr

SCORERS = ["minicheck_roberta_large", "alignscore_large"]


def ok_row(key, record="train:1", text="First claim here. Second claim here. Third one."):
    return {"key": key, "system": "led", "param": 0, "record_id": record, "stratum": "short", "status": "ok",
            "delivered": {"240": text}, "gpu_seconds": 3.0,
            "flags": {"no_eos": False, "repetition": False, "underfill": True, "truncated_tail": False, "forced_cut": False}}


def failed_row(key):
    return {"key": key, "system": "led", "param": 0, "record_id": "train:2", "stratum": "short", "status": "failed",
            "delivered": None, "flags": None, "gpu_seconds": None}


def test_claims_split_sentences_skip_failed_and_use_item_ids():
    items = sr.claims_from_rows([ok_row("led|0|train:1"), failed_row("led|0|train:2")], 240)
    assert [i["item_id"] for i in items] == ["led|0|train:1#0", "led|0|train:1#1", "led|0|train:1#2"]
    assert items[0]["claim"] == "First claim here." and items[0]["record_id"] == "train:1"


def test_only_candidate_rows_at_the_selected_param_are_scored():
    rows = [{"system": "led", "param": 0}, {"system": "led", "param": 384}, {"system": "bart", "param": 0},
            {"system": "lead3", "param": None}]
    selection = {"led": {"selected": 384}, "bart": {"selected": 0}}
    assert sr.rows_at_selected(rows, selection) == [rows[1], rows[2]]
    with pytest.raises(ValueError, match="no selected parameter"):
        sr.rows_at_selected(rows, {"led": {"selected": None}})


def test_test_scoring_covers_controls_and_needs_faith_only_where_the_rule_does():
    from experiments.scripts import tib_summ_v2_generate as gen
    protocol = gen.load_protocol()
    rows = []
    for system, param in (("led", 384), ("led", 0), ("bart", 384), ("lead3", None), ("lexrank", None)):
        rows.append({**ok_row(f"{system}|{param}|train:1"), "system": system, "param": param})
    kept, faithful = sr.rows_for_test(rows, protocol)
    assert sorted((r["system"], r["param"]) for r in kept if r["param"] is not None) == [("bart", 384), ("led", 384)]
    assert {r["system"] for r in kept} == {"led", "bart", "lead3", "lexrank"} and faithful == {"led", "bart", "lead3"}
    items = sr.claims_from_rows([r for r in kept if r["system"] in faithful], 240)
    faith = sr.faith_by_key(scores(items, lambda s, n: 0.6), SCORERS, items)
    out = sr.score_rows(kept, 240, {"train:1": "ref"}, faith, SCORERS, rouge=lambda a, b: 0.1, faithful_systems=faithful)
    by_system = {r["system"]: r for r in out}
    assert by_system["lexrank"]["faith"] == {} and set(by_system["lead3"]["faith"]) == set(SCORERS)
    # the frozen rule accepts rows of this shape
    from experiments.scripts import tib_summ_v2_rule as rule
    rule._index(out, protocol["candidates"] + [protocol["gates"]["floor"]["control"]], protocol["valid_scorers"])
    with pytest.raises(ValueError, match="no rows"):
        sr.rows_for_test([r for r in rows if r["system"] != "lead3"], protocol)


def scores(items, value):
    return [{sr.ID_FIELD: i[sr.ID_FIELD], "scorer": s, "prob": value(s, n)} for s in SCORERS
            for n, i in enumerate(items)]


def test_faith_is_the_mean_over_a_summarys_sentences():
    items = sr.claims_from_rows([ok_row("k")], 240)
    out = sr.faith_by_key(scores(items, lambda s, n: [0.9, 0.6, 0.3][n] if s == SCORERS[0] else 0.5), SCORERS, items)
    assert out["k"][SCORERS[0]] == pytest.approx(0.6) and out["k"][SCORERS[1]] == pytest.approx(0.5)


def test_missing_claim_score_is_an_error():
    items = sr.claims_from_rows([ok_row("k")], 240)
    partial = scores(items, lambda s, n: 0.5)[:-1]
    with pytest.raises(ValueError, match="no score"):
        sr.faith_by_key(partial, SCORERS, items)


def test_score_rows_have_the_rule_shape():
    rows = [ok_row("led|0|train:1"), failed_row("led|0|train:2")]
    items = sr.claims_from_rows(rows, 240)
    faith = sr.faith_by_key(scores(items, lambda s, n: 0.7), SCORERS, items)
    out = sr.score_rows(rows, 240, {"train:1": "ref"}, faith, SCORERS, rouge=lambda ref, hyp: 0.25)
    assert out[0]["rougeL"] == 0.25 and out[0]["faith"] == {s: pytest.approx(0.7) for s in SCORERS}
    assert set(out[0]["flags"]) == {"no_eos", "repetition", "underfill"} and out[0]["gpu_seconds"] == 3.0
    assert out[1]["status"] == "failed" and "rougeL" not in out[1]


def test_rouge_l_identical_and_disjoint():
    pytest.importorskip("rouge_score")
    assert sr.rouge_l("the cat sat on the mat", "the cat sat on the mat") == pytest.approx(1.0)
    assert sr.rouge_l("alpha beta gamma", "delta epsilon zeta") == 0.0
