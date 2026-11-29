"""tib-summ-v2 scorer controls on synthetic transcripts: each transformation, determinism, caps. No TIB text."""
import random

import pytest

from experiments.scripts import tib_summ_v2_controls as ctl

SOURCE_A = (
    "So the Rolling Mill in Duisburg produced 4500 tons of steel in 1998 and it was a large plant. "
    "The engineers at Thyssen said the furnace was ready for the new alloy after 12 weeks of work. "
    "Nobody believed the project could finish early because the supplier had delayed every delivery. "
    "We can see that the temperature rises quickly when the rods pass through the second stand today."
)
SOURCE_B = (
    "In Berlin the Technical University opened a laboratory for robotics with 25 students every year. "
    "The professor Mueller explained that the sensors are calibrated by hand before each experiment starts. "
    "A grant from the Siemens foundation paid for the equipment and the new building during 2011 and 2012."
)


def sources():
    return {"train:1": SOURCE_A, "train:2": SOURCE_B}


def strata():
    return {"train:1": "short", "train:2": "short"}


def test_candidate_sentences_bounds():
    for s in ctl.candidate_sentences(SOURCE_A + " Short one. " + " ".join(["word"] * 80) + "."):
        assert ctl.MIN_WORDS <= len(s.split()) <= ctl.MAX_WORDS


def test_verbatim_and_normalized():
    sentence = "The engineers at Thyssen said the furnace was ready, after 12 weeks of work."
    assert ctl.make_verbatim(sentence) == sentence
    normalized = ctl.make_normalized(sentence)
    assert normalized == "the engineers at thyssen said the furnace was ready after 12 weeks of work"


def test_number_swap_changes_only_the_number_and_avoids_source_numbers():
    sentence = "The Rolling Mill in Duisburg produced 4500 tons of steel in 1998 and it was a large plant."
    for seed in range(20):
        out = ctl.make_number_swap(sentence, source=SOURCE_A, rng=random.Random(seed))
        assert out != sentence
        old, new = sentence.split(), out.split()
        diff = [(a, b) for a, b in zip(old, new) if a != b]
        assert len(old) == len(new) and len(diff) == 1
        assert diff[0][0] in ("4500", "1998") and diff[0][1].isdigit() and len(diff[0][1]) == len(diff[0][0])
        assert diff[0][1] not in ctl.NUMBER.findall(SOURCE_A)


def test_number_swap_none_without_a_number():
    assert ctl.make_number_swap("No digits appear in this sentence at all today.", source="", rng=random.Random(0)) is None


def test_name_swap_replaces_a_non_initial_name_with_a_foreign_one():
    sentence = "The engineers at Thyssen said the furnace was ready for the new alloy."
    out = ctl.make_name_swap(sentence, source=SOURCE_A, rng=random.Random(1), foreign_names=["Berlin", "Siemens"])
    assert out != sentence and ("Berlin" in out or "Siemens" in out) and "Thyssen" not in out


def test_name_swap_ignores_sentence_initial_word_and_needs_foreign_names():
    sentence = "Engineers said the furnace was ready for the new alloy after the long winter."
    assert ctl.make_name_swap(sentence, source=SOURCE_A, rng=random.Random(1), foreign_names=["Berlin"]) is None
    named = "The engineers at Thyssen said the furnace was ready for the new alloy."
    assert ctl.make_name_swap(named, source=SOURCE_A, rng=random.Random(1), foreign_names=[]) is None
    assert ctl.make_name_swap(named, source=SOURCE_A, rng=random.Random(1), foreign_names=["Thyssen"]) is None


def test_negation_inserted_once_after_first_auxiliary():
    out = ctl.make_negation("We can see that the temperature rises quickly when the rods pass through.")
    assert out == "We can not see that the temperature rises quickly when the rods pass through."


def test_negation_skips_negated_and_auxiliaryless_sentences():
    assert ctl.make_negation("Nobody believed the project could finish early because of delays.") is None
    assert ctl.make_negation("The furnace isn't ready for the new alloy after twelve weeks.") is None
    assert ctl.make_negation("Engineers measure the temperature of the rods during every shift.") is None


def test_build_controls_kinds_labels_and_caps():
    rows = ctl.build_controls(sources(), strata(), seed=7, per_kind=6, max_per_record=3)
    counts = ctl.kind_counts(rows)
    assert set(counts) == set(ctl.KINDS) and all(0 < n <= 6 for n in counts.values())
    assert len({r["control_id"] for r in rows}) == len(rows)
    for r in rows:
        assert r["label"] == (1 if r["kind"] in ctl.FAITHFUL_KINDS else 0)
    for kind in ctl.KINDS:
        per_record = [sum(1 for r in rows if r["kind"] == kind and r["record_id"] == rid) for rid in sources()]
        assert max(per_record) <= 3


def test_faithful_claims_come_from_the_paired_source_and_unfaithful_change_it():
    texts = sources()
    rows = ctl.build_controls(texts, strata(), seed=3, per_kind=5)
    for r in rows:
        if r["kind"] == "verbatim":
            assert r["claim"] in texts[r["record_id"]]
        if r["kind"] == "cross_record":
            assert r["base_record_id"] != r["record_id"] and r["claim"] in texts[r["base_record_id"]]
            assert r["claim"] not in texts[r["record_id"]]
        if r["kind"] in ("name_swap", "number_swap", "negation"):
            assert r["claim"] not in texts[r["record_id"]]


def test_deterministic_and_seed_sensitive():
    a = ctl.serialize(ctl.build_controls(sources(), strata(), seed=11, per_kind=5))
    assert a == ctl.serialize(ctl.build_controls(sources(), strata(), seed=11, per_kind=5))
    assert a != ctl.serialize(ctl.build_controls(sources(), strata(), seed=12, per_kind=5))


def test_needs_two_sources():
    with pytest.raises(ValueError):
        ctl.build_controls({"train:1": SOURCE_A}, {"train:1": "short"}, seed=1)
