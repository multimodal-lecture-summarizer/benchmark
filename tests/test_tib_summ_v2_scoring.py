"""tib-summ-v2 scoring helpers: source join with hash check, resumable scoring. Fake scorers, no model."""
import gzip
import hashlib
import json

import pytest

from experiments.scripts import tib_summ_v2_scoring as sc


def records_file(tmp_path, texts, corrupt=None):
    path = tmp_path / "records.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for rid, text in texts.items():
            digest = hashlib.sha256(text.encode()).hexdigest()
            f.write(json.dumps({"record_id": rid, "source_normalized": text,
                                "source_normalized_sha256": "0" * 64 if rid == corrupt else digest}) + "\n")
    return path


def test_load_sources_returns_only_wanted(tmp_path):
    path = records_file(tmp_path, {"a": "one", "b": "two", "c": "three"})
    assert sc.load_sources(path, ["a", "c"]) == {"a": "one", "c": "three"}


def test_load_sources_rejects_hash_mismatch_and_missing(tmp_path):
    path = records_file(tmp_path, {"a": "one", "b": "two"}, corrupt="b")
    with pytest.raises(ValueError, match="hash"):
        sc.load_sources(path, ["b"])
    with pytest.raises(ValueError, match="missing"):
        sc.load_sources(path, ["a", "zzz"])


def test_score_items_resumes_without_rescoring(tmp_path):
    items = [{"control_id": f"c{i}", "record_id": "a", "claim": f"claim {i}"} for i in range(4)]
    calls = []

    def fake(source, claims):
        calls.append(claims[0])
        return [0.25 * len(claims[0]) / 7]

    out = tmp_path / "scores.jsonl"
    assert sc.score_items(items[:2], {"a": "src"}, "alignscore_large", fake, out) == 2
    assert sc.score_items(items, {"a": "src"}, "alignscore_large", fake, out) == 2
    assert calls == ["claim 0", "claim 1", "claim 2", "claim 3"]
    rows = sc.read_jsonl(out)
    assert [r["control_id"] for r in rows] == ["c0", "c1", "c2", "c3"] and {r["scorer"] for r in rows} == {"alignscore_large"}


def test_scorers_resume_independently(tmp_path):
    items = [{"control_id": "c0", "record_id": "a", "claim": "x"}]
    out = tmp_path / "scores.jsonl"
    sc.score_items(items, {"a": "s"}, "alignscore_large", lambda s, c: [0.9], out)
    assert sc.score_items(items, {"a": "s"}, "minicheck_roberta_large", lambda s, c: [0.8], out) == 1
    assert len(sc.read_jsonl(out)) == 2


def test_fp32_is_unchanged_and_fp16_runs_inside_autocast():
    from contextlib import contextmanager
    events = []

    def score(source, claims):
        events.append("score")
        return [0.5]

    assert sc.with_precision(score, "fp32") is score

    @contextmanager
    def fake_autocast():
        events.append("enter")
        yield
        events.append("exit")

    assert sc.with_precision(score, "fp16", autocast=fake_autocast)("s", ["c"]) == [0.5]
    assert events == ["enter", "score", "exit"]
    with pytest.raises(ValueError):
        sc.with_precision(score, "bf16")


def test_check_sample_is_balanced_and_deterministic():
    items = [{"control_id": f"{k}:{i}", "kind": k} for k in ("verbatim", "negation") for i in range(20)]
    sample = sc.check_sample(items, 5)
    assert sorted(i["kind"] for i in sample) == ["negation"] * 5 + ["verbatim"] * 5
    assert sample == sc.check_sample(list(reversed(items)), 5)


def test_compare_scores_flags_differences_beyond_the_limits():
    reference = [{"control_id": f"c{i}", "scorer": "a", "prob": 0.9} for i in range(200)]
    near = [{**r, "prob": 0.895} for r in reference]
    out = sc.compare_scores(reference, near, 0.5)["a"]
    assert out["equivalent"] and out["n"] == 200 and out["max_abs_diff"] == pytest.approx(0.005)
    flips = [{**r, "prob": 0.4 if i < 3 else 0.9} for i, r in enumerate(reference)]  # 1.5% flag changes
    out = sc.compare_scores(reference, flips, 0.5)["a"]
    assert out["flag_disagreement"] == pytest.approx(0.015) and not out["equivalent"]
    drift = [{**r, "prob": 0.85} for r in reference]  # same flags, probabilities drift by 0.05
    assert not sc.compare_scores(reference, drift, 0.5)["a"]["equivalent"]
    with pytest.raises(ValueError, match="no reference"):
        sc.compare_scores(reference, [{"control_id": "zz", "scorer": "a", "prob": 0.1}], 0.5)


def test_notebook_scores_candidates_in_the_protocol_precision():
    from experiments.scripts import build_tib_summ_v2_scoring_notebook as build
    protocol = json.loads((build.ROOT / "experiments/registry/protocols/tib-summ-v2/protocol.json").read_text(encoding="utf-8"))
    setup = build.build_notebook().cells[1].source
    assert protocol["scoring_precision"] in sc.PRECISIONS
    assert f'PRECISION = "{protocol["scoring_precision"]}"' in setup and 'JOB = "dev_claims"' in setup
    check = protocol["scoring_precision_check"]
    assert all(r["flag_disagreement"] <= sc.FP16_MAX_FLAG_DISAGREEMENT and r["mean_abs_diff"] <= sc.FP16_MAX_MEAN_ABS_DIFF
               for r in check["result"].values())


class _ClassOnly:
    """Like Lightning 2's restricted classmethod: usable on the class, rejected on an instance."""

    def __init__(self, fn):
        self.fn = fn

    def __get__(self, instance, owner):
        if instance is not None:
            raise TypeError("The classmethod `load_from_checkpoint` cannot be called on an instance.")
        return lambda **kw: self.fn(owner, **kw)


def _fake_model(fail_first_with=None):
    calls = []

    def load(cls, checkpoint_path, strict=True, **kw):
        calls.append(kw)
        if fail_first_with and len(calls) == 1:
            raise fail_first_with
        return cls()

    class Model:
        load_from_checkpoint = _ClassOnly(load)
    return Model, calls


def test_alignscore_patch_makes_instance_call_work():
    model, _ = _fake_model()
    with pytest.raises(TypeError):
        model().load_from_checkpoint(checkpoint_path="x")
    state = sc.patch_alignscore_checkpoint_loading(model)
    assert isinstance(model().load_from_checkpoint(checkpoint_path="x", strict=False), model)
    assert state == {"patched_instance_call": True, "weights_only_false_retry": False}
    assert sc.patch_alignscore_checkpoint_loading(model) is state  # idempotent


def test_alignscore_patch_retries_once_without_weights_only():
    model, calls = _fake_model(fail_first_with=RuntimeError("Unsupported global: GLOBAL argparse.Namespace"))
    state = sc.patch_alignscore_checkpoint_loading(model)
    model().load_from_checkpoint(checkpoint_path="x", strict=False)
    assert state["weights_only_false_retry"] and calls[1] == {"weights_only": False}


def test_alignscore_patch_does_not_swallow_other_errors():
    model, _ = _fake_model(fail_first_with=RuntimeError("disk full"))
    sc.patch_alignscore_checkpoint_loading(model)
    with pytest.raises(RuntimeError, match="disk full"):
        model().load_from_checkpoint(checkpoint_path="x")


def test_load_scorers_reports_failures_without_substituting():
    original = dict(sc.LOADERS)
    try:
        sc.LOADERS["alignscore_large"] = lambda: (_ for _ in ()).throw(ImportError("no alignscore"))
        sc.LOADERS["minicheck_roberta_large"] = lambda: ("fn", {"ok": True})
        available, errors = sc.load_scorers()
    finally:
        sc.LOADERS.update(original)
    assert list(available) == ["minicheck_roberta_large"] and "ImportError" in errors["alignscore_large"]
