"""tib-summ-v2 phase 7 analysis on synthetic records: input checks, once-only guard, end-to-end run. No TIB text."""
import gzip
import hashlib
import json

import pytest

from experiments.scripts import tib_summ_v2_analysis as an
from experiments.scripts import tib_summ_v2_generate as gen
from experiments.scripts import tib_summ_v2_score_rows as sr

PROTOCOL = gen.load_protocol()
PRIMARY, CAPS = gen.word_caps(PROTOCOL)
SCORERS = PROTOCOL["valid_scorers"]
SYSTEMS = PROTOCOL["candidates"] + PROTOCOL["controls"]
STRATA = ("short", "medium", "long")
IDS = [f"fake:{i:02d}" for i in range(30)]


def world(underfill=None, rouge=None):
    """(outputs by key, score rows). underfill: system -> number of short summaries; rouge: system -> offset."""
    underfill, rouge = underfill or {}, rouge or {}
    outputs, scores = {}, []
    params = {**PROTOCOL["selected_parameters"], **{c: None for c in PROTOCOL["controls"]}}
    for system in SYSTEMS:
        for k, rid in enumerate(IDS):
            length = 20 if k < underfill.get(system, 0) else 60
            raw = " ".join(" ".join(f"{system}{k}w{j}x{n}" for n in range(6)) + "." for j in range(length))  # no repeats
            row = gen.make_row({"system": system, "param": params[system], "record_id": rid, "stratum": STRATA[k % 3]},
                               {"raw": raw, "hit_budget": False, "seconds": 2.0 + k % 3}, PRIMARY, CAPS)
            outputs[row["key"]] = row
            faith = {s: 0.8 + 0.01 * (k % 5) for s in SCORERS} if system != "lexrank" else {}
            scores.append({"record_id": rid, "system": system, "stratum": row["stratum"], "status": "ok",
                           "param": params[system], "gpu_seconds": row["gpu_seconds"],
                           "flags": {f: row["flags"][f] for f in ("no_eos", "repetition", "underfill")},
                           "rougeL": 0.25 + rouge.get(system, 0.0) + 0.002 * (k % 7) - (0.1 if system == "lead3" else 0),
                           "faith": faith})
    return outputs, scores


def run(outputs, scores, protocol=PROTOCOL):
    return an.analyze(scores, outputs, {i: "reference words here" for i in IDS}, protocol, resamples=300,
                      rouge=lambda ref, hyp: 0.3)


def test_both_candidates_failing_g1_is_inconclusive_and_tables_are_still_reported():
    outputs, scores = world(underfill={"led": 12, "bart": 6})
    report = run(outputs, scores)
    assert report["decision"]["label"] == "inconclusive" and "g4" not in report["decision"]["trace"]
    assert report["decision"]["trace"]["g1"]["led"]["exceeded"] == ["underfill"]  # for the intended reason only
    assert report["decision"]["trace"]["g1"]["bart"]["exceeded"] == ["underfill"]
    d = report["descriptive_only"]
    assert not d["reliability_all_systems"]["led"]["pass"] and set(d["reliability_all_systems"]) == set(SYSTEMS)
    assert set(d["paired_differences"]) == {"rougeL", *SCORERS}
    assert "led - bart" in d["paired_differences"]["rougeL"] and "led - lexrank" in d["paired_differences"]["rougeL"]
    assert "led - lexrank" not in d["paired_differences"][SCORERS[0]]  # lexrank has no faithfulness scores
    assert set(d["secondary_rouge_l"]) == {"120", "350"}
    assert set(d["delta_f_sensitivity_labels"]) == {"0.03", "0.08"}
    assert d["lengths_and_cost"]["led"]["n_ok"] == len(IDS) and d["scorer_agreement"]["led"]["n"] == len(IDS)
    assert [e["metric"] for e in report["declared_not_computed"]] == ["bertscore_f1"]
    assert "qwen25_7b_awq" in report["excluded_candidates"]


def test_the_label_comes_from_the_rule():
    outputs, scores = world(rouge={"bart": 0.05})
    report = run(outputs, scores)
    assert all(report["decision"]["trace"]["g1"][c]["pass"] for c in PROTOCOL["candidates"])
    assert report["decision"]["label"] == "switch:bart"
    pair = report["descriptive_only"]["paired_differences"]["rougeL"]["led - bart"]
    assert pair["mean"] == pytest.approx(-0.05) and pair["high"] < 0 and pair["mean_b"] > pair["mean_a"]


def test_check_rows_rejects_missing_duplicate_and_altered_rows():
    outputs, scores = world()
    an.check_rows(scores, outputs, PROTOCOL, IDS)
    with pytest.raises(ValueError, match="cover"):
        an.check_rows(scores[1:], outputs, PROTOCOL, IDS)
    with pytest.raises(ValueError, match="duplicate"):
        an.check_rows(scores + scores[:1], outputs, PROTOCOL, IDS)
    altered = [{**scores[0], "flags": {**scores[0]["flags"], "underfill": True}}] + scores[1:]
    with pytest.raises(ValueError, match="flags or cost"):
        an.check_rows(altered, outputs, PROTOCOL, IDS)
    cheaper = [{**scores[0], "gpu_seconds": 0.5}] + scores[1:]
    with pytest.raises(ValueError, match="flags or cost"):
        an.check_rows(cheaper, outputs, PROTOCOL, IDS)


def files(tmp_path):
    """A complete synthetic run on disk, with its own locked protocol over the synthetic IDs."""
    protocol_dir, results, data = tmp_path / "protocol", tmp_path / "results", tmp_path / "data"
    for d in (protocol_dir, results, data):
        d.mkdir()
    protocol = json.loads(json.dumps(PROTOCOL))
    protocol["split"]["test_ids_sha256"] = gen.sha256_text("\n".join(sorted(IDS)))
    protocol["statistics"]["resamples"] = 200
    text = json.dumps(protocol)
    (protocol_dir / "protocol.json").write_text(text, encoding="utf-8")
    (protocol_dir / "protocol.lock.sha256").write_text(hashlib.sha256(text.encode()).hexdigest() + "  protocol.json\n")
    (protocol_dir / "split.json").write_text(json.dumps(
        {"test_ids": IDS, "strata": {r: STRATA[k % 3] for k, r in enumerate(IDS)}}))
    outputs, scores = world(underfill={"led": 12, "bart": 6})
    dump = lambda rows: "".join(json.dumps(r) + "\n" for r in rows)
    (data / "test_outputs.jsonl").write_text(dump(outputs.values()), encoding="utf-8", newline="\n")
    (data / "test_score_rows.jsonl").write_text(dump(scores), encoding="utf-8", newline="\n")
    (data / "test_claim_scores.jsonl").write_text("{}\n")
    (results / "run_log.json").write_text(json.dumps(
        {"generation": {"test_outputs_sha256": an.sha256_file(data / "test_outputs.jsonl")}}))
    records = tmp_path / "records.jsonl.gz"
    with gzip.open(records, "wt", encoding="utf-8") as handle:
        for r in IDS:
            handle.write(json.dumps({"record_id": r, "reference_normalized": "a reference"}) + "\n")
    return ["--protocol-dir", str(protocol_dir), "--results-dir", str(results), "--data-dir", str(data),
            "--records", str(records)], protocol_dir, results, data


def test_main_writes_once_then_refuses(tmp_path, capsys):
    pytest.importorskip("rouge_score")
    argv, _, results, _ = files(tmp_path)
    an.main(argv)
    assert "LABEL: inconclusive" in capsys.readouterr().out
    result = json.loads((results / "analysis_result.json").read_text(encoding="utf-8"))
    assert result["decision"]["label"] == "inconclusive" and result["inputs_sha256"]["test_outputs"]
    assert (results / "analysis_result.sha256").read_text().split()[0] == an.sha256_file(results / "analysis_result.json")
    assert (results / "test_scores.jsonl").exists()
    with pytest.raises(SystemExit, match="applied once"):
        an.main(argv)


@pytest.mark.parametrize("tamper", ["protocol", "outputs"])
def test_main_refuses_changed_protocol_or_outputs(tmp_path, tamper):
    argv, protocol_dir, results, data = files(tmp_path)
    target = protocol_dir / "protocol.json" if tamper == "protocol" else data / "test_outputs.jsonl"
    target.write_text(target.read_text(encoding="utf-8") + " \n", encoding="utf-8")
    with pytest.raises((ValueError, SystemExit), match="lock|run log"):
        an.main(argv)
    assert not (results / "analysis_result.json").exists()
