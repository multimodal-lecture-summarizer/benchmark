"""Phase 7 of tib-summ-v2: apply the frozen rule once to the test scores and tabulate what the report needs (CPU).

Written before any test score existed. The label comes only from tib_summ_v2_rule.decide on the locked
protocol. Everything else here is descriptive: it cannot change the label, and no table below re-runs the rule
with another threshold except the delta_f sensitivity the protocol declared.

Refuses to run if the result already exists (the rule is applied once), if protocol.json differs from its
lock, if the test outputs differ from the run log, or if a score row disagrees with its generated row.
"""
from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import json
import os
import statistics
from pathlib import Path

from experiments.scripts import tib_summ_v2_generate as gen
from experiments.scripts import tib_summ_v2_rule as rule
from experiments.scripts.tib_summ_v2_score_rows import rouge_l
from experiments.scripts.tib_summ_v2_scorer_gate import scorer_agreement

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_DIR = ROOT / "experiments/registry/protocols/tib-summ-v2"
RESULTS_DIR = ROOT / "experiments/registry/results/tib-summ-v2"
DATA_DIR = ROOT / "research-data/tib-summ-v2"
RECORDS = ROOT / "research-data/tib-qualification-261019-1703/eda/canonical_records.jsonl.gz"


def check_rows(score_rows: list[dict], outputs: dict[str, dict], protocol: dict, record_ids: list[str]) -> None:
    """Every (record, system) cell exactly once, and each score row agrees with the row that was generated."""
    systems = protocol["candidates"] + protocol["controls"]
    params = {**protocol["selected_parameters"], **{c: None for c in protocol["controls"]}}
    expected = {(r, s) for r in record_ids for s in systems}
    seen = [(r["record_id"], r["system"]) for r in score_rows]
    if len(seen) != len(set(seen)):
        raise ValueError("duplicate score rows")
    if set(seen) != expected:
        raise ValueError(f"score rows cover {len(set(seen) & expected)} of {len(expected)} cells "
                         f"and {len(set(seen) - expected)} unexpected ones")
    for row in score_rows:
        key = gen.task_key(row["system"], params[row["system"]], row["record_id"])
        made = outputs.get(key)
        if made is None:
            raise ValueError(f"no generated row for {key}")
        if row["status"] != made["status"] or row["stratum"] != made["stratum"]:
            raise ValueError(f"{key}: status or stratum differs from the generated row")
        if row["status"] == "ok" and (any(row["flags"][f] != made["flags"][f] for f in rule.RELIABILITY_FLAGS)
                                      or row["gpu_seconds"] != made["gpu_seconds"]):
            raise ValueError(f"{key}: flags or cost differ from the generated row")


def _table(rows):
    table, strata = {}, {}
    for row in rows:
        table.setdefault(row["system"], {})[row["record_id"]] = row
        strata[row["record_id"]] = row["stratum"]
    return table, strata


def _score(row, metric):
    if metric == "rougeL":
        return row.get("rougeL")
    return row.get("faith", {}).get(metric)


def _values(table, system, metric, failed_as_zero=False):
    out = {}
    for record_id, row in table[system].items():
        if row["status"] == "ok" and _score(row, metric) is not None:
            out[record_id] = _score(row, metric)
        elif row["status"] != "ok" and failed_as_zero:
            out[record_id] = 0.0
    return out


def paired_tables(rows, protocol, resamples, failed_as_zero=False) -> dict:
    """a - b for every pair of candidates and each candidate minus each control, on ROUGE-L and every scorer."""
    table, strata = _table(rows)
    stats = protocol["statistics"]
    candidates = protocol["candidates"]
    pairs = [(a, b) for i, a in enumerate(candidates) for b in candidates[i + 1:]]
    pairs += [(a, c) for a in candidates for c in protocol["controls"]]
    out = {}
    for metric in ["rougeL", *protocol["valid_scorers"]]:
        for a, b in pairs:
            va, vb = _values(table, a, metric, failed_as_zero), _values(table, b, metric, failed_as_zero)
            if not va or not vb:
                continue  # a control without faithfulness scores
            result = rule.contrast(va, vb, strata, resamples, stats["seed"], stats["confidence_level"])
            common = sorted(set(va) & set(vb))
            result["mean_a"] = statistics.fmean(va[i] for i in common)
            result["mean_b"] = statistics.fmean(vb[i] for i in common)
            out.setdefault(metric, {})[f"{a} - {b}"] = result
    return out


def secondary_rouge(outputs, protocol, references, resamples, rouge=rouge_l) -> dict:
    """ROUGE-L at the secondary word caps (descriptive): mean per system and the candidate contrast."""
    stats = protocol["statistics"]
    caps = [e["delivered_word_cap"] for e in protocol["secondary_endpoints"] if e["metric"] == "rougeL_f1"]
    out = {}
    for cap in caps:
        scores, strata = {}, {}
        for row in outputs.values():
            if row["status"] == "ok":
                scores.setdefault(row["system"], {})[row["record_id"]] = rouge(references[row["record_id"]], row["delivered"][str(cap)])
                strata[row["record_id"]] = row["stratum"]
        a, b = protocol["candidates"][:2]
        out[str(cap)] = {"mean": {s: statistics.fmean(v.values()) for s, v in sorted(scores.items())},
                         f"{a} - {b}": rule.contrast(scores[a], scores[b], strata, resamples, stats["seed"],
                                                     stats["confidence_level"])}
    return out


def lengths_and_cost(outputs, protocol) -> dict:
    primary = str(protocol["primary_endpoint"]["delivered_word_cap"])
    out = {}
    for system in protocol["candidates"] + protocol["controls"]:
        ok = [r for r in outputs.values() if r["system"] == system and r["status"] == "ok"]
        words = [len(r["delivered"][primary].split()) for r in ok]
        out[system] = {"n_ok": len(ok), "median_delivered_words": statistics.median(words) if words else None,
                       "mean_gpu_seconds": statistics.fmean(r["gpu_seconds"] for r in ok) if ok else None,
                       "truncated_tail": sum(r["flags"]["truncated_tail"] for r in ok)}
    return out


def delta_f_sensitivity(rows, protocol, resamples) -> dict:
    """The rule's label at the protocol's declared alternative delta_f values. Descriptive: never the label."""
    out = {}
    for delta in protocol["statistics"]["descriptive_sensitivity"]["delta_f"]:
        other = copy.deepcopy(protocol)
        other["gates"]["g3_faithfulness_noninferiority"]["margin_delta_f"] = delta
        out[str(delta)] = rule.decide(rows, other, resamples=resamples)["label"]
    return out


def analyze(score_rows, outputs, references, protocol, resamples=None, rouge=rouge_l) -> dict:
    """The decision (rule applied once) and the descriptive tables. outputs: {key: generated row}."""
    resamples = resamples or protocol["statistics"]["resamples"]
    decision = rule.decide(score_rows, protocol, resamples=resamples)
    table, _ = _table(score_rows)
    limits = protocol["gates"]["g1_reliability_max_rate"]
    systems = protocol["candidates"] + protocol["controls"]
    return {
        "decision": decision,
        "descriptive_only": {
            "note": "none of these can change the label",
            "reliability_all_systems": {s: rule.reliability(table, s, limits) for s in systems},
            "paired_differences": paired_tables(score_rows, protocol, resamples),
            "paired_differences_failed_as_zero": paired_tables(score_rows, protocol, resamples, failed_as_zero=True),
            "delta_f_sensitivity_labels": delta_f_sensitivity(score_rows, protocol, resamples),
            "secondary_rouge_l": secondary_rouge(outputs, protocol, references, resamples, rouge),
            "lengths_and_cost": lengths_and_cost(outputs, protocol),
            "scorer_agreement": scorer_agreement(
                [r for r in score_rows if r["status"] == "ok" and r.get("faith")], protocol["valid_scorers"],
                protocol["scorer_controls"]["descriptive_agreement_min_rho"]),
        },
        "declared_not_computed": [e for e in protocol["secondary_endpoints"] if e["metric"] != "rougeL_f1"],
        "amendments": [a["what"] for a in protocol["amendments"]],
        "excluded_candidates": protocol.get("excluded_candidates", {}),
    }


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def locked_protocol(protocol_dir: Path) -> dict:
    path = protocol_dir / "protocol.json"
    lock = (protocol_dir / "protocol.lock.sha256").read_text(encoding="utf-8").split()[0]
    if hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != lock:
        raise ValueError("protocol.json differs from its lock; the rule is applied only to the locked protocol")
    return json.loads(path.read_text(encoding="utf-8"))


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--protocol-dir", type=Path, default=PROTOCOL_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--records", type=Path, default=RECORDS)
    args = parser.parse_args(argv)
    result_path = args.results_dir / "analysis_result.json"
    if result_path.exists():
        raise SystemExit(f"{result_path.name} exists: the rule is applied once. Read that file.")
    protocol = locked_protocol(args.protocol_dir)
    run_log = json.loads((args.results_dir / "run_log.json").read_text(encoding="utf-8"))
    outputs_path = args.data_dir / "test_outputs.jsonl"
    if sha256_file(outputs_path) != run_log["generation"]["test_outputs_sha256"]:
        raise SystemExit("test_outputs.jsonl differs from the run log")
    outputs = gen.latest_rows(gen.read_rows(outputs_path))
    split = json.loads((args.protocol_dir / "split.json").read_text(encoding="utf-8"))
    record_ids = [r["record_id"] for r in gen.split_records(split, protocol, "test")]
    scores_path = args.data_dir / "test_score_rows.jsonl"
    score_rows = gen.read_rows(scores_path)
    check_rows(score_rows, outputs, protocol, record_ids)

    wanted, references = set(record_ids), {}
    with gzip.open(args.records, "rt", encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            if record["record_id"] in wanted:
                references[record["record_id"]] = record["reference_normalized"]

    report = analyze(score_rows, outputs, references, protocol)
    gate_path = args.data_dir / "scorer_gate.json"
    report["scorer_validation"] = json.loads(gate_path.read_text(encoding="utf-8")) if gate_path.exists() else None
    report["inputs_sha256"] = {
        "protocol_lf": (args.protocol_dir / "protocol.lock.sha256").read_text(encoding="utf-8").split()[0],
        "test_outputs": sha256_file(outputs_path), "test_score_rows": sha256_file(scores_path),
        "test_claim_scores": sha256_file(args.data_dir / "test_claim_scores.jsonl"),
        "analysis_script_lf": hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        "rule_script_lf": hashlib.sha256(Path(rule.__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
    }
    args.results_dir.mkdir(parents=True, exist_ok=True)
    # Score rows carry IDs, flags and numbers only, so they can sit with the results.
    _write_atomic(args.results_dir / "test_scores.jsonl", scores_path.read_text(encoding="utf-8"))
    _write_atomic(result_path, json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
    _write_atomic(args.results_dir / "analysis_result.sha256", f"{sha256_file(result_path)}  analysis_result.json\n")
    print("LABEL:", report["decision"]["label"])
    for system, gate in report["decision"]["trace"]["g1"].items():
        print(f"  G1 {system}: {'pass' if gate['pass'] else 'FAIL ' + str(gate['exceeded'])}",
              {k: round(v, 3) for k, v in gate["rates"].items()})
    print("written:", result_path.name)


if __name__ == "__main__":
    main()
