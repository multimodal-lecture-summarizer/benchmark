"""Decision rule of the tib-summ-v2 summarization benchmark (CPU only, reads scores, never model outputs).

The rule is frozen in protocol.json before any test output exists. Order:
G1 reliability -> G2 valid scorers -> G3 faithfulness non-inferiority -> G4 quality -> tie-break -> floor.
Every threshold comes from the protocol; this module holds none of its own.

Input rows, one per (record, system); every required system must cover the same record set:
    {"record_id", "system", "stratum", "status": "ok" | "failed",
     "flags": {"no_eos": bool, "repetition": bool, "underfill": bool},   # required on ok rows
     "rougeL": float,                   # ok rows: primary endpoint (ROUGE-L F1 at the primary delivered cap)
     "faith": {scorer_name: float},     # ok rows: mean support probability, one value per valid scorer
     "gpu_seconds": float}              # ok rows
Means used for ranking and contrasts are always taken over the records every compared system scored.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from experiments.scripts.tib_final523_analysis import STRATA, bootstrap, holm

PROTOCOL = Path(__file__).resolve().parents[1] / "registry/protocols/tib-summ-v2/protocol.json"
RELIABILITY_FLAGS = ("no_eos", "repetition", "underfill")


def _mean(values):
    return math.fsum(values) / len(values) if values else None


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _index(rows, required, scorers):
    """{system: {record_id: row}} and {record_id: stratum}, after validating every row.

    Rejects: duplicates, unknown or inconsistent strata, missing systems, systems that do not cover the
    same record set (a missing row would otherwise escape the G1 denominator), and ok rows without flags,
    with a non-finite score, or without a score for some valid scorer.
    """
    table, strata = {}, {}
    for row in rows:
        system, record_id, stratum = row["system"], row["record_id"], row["stratum"]
        if stratum not in STRATA:
            raise ValueError(f"unknown stratum {stratum!r}")
        if strata.setdefault(record_id, stratum) != stratum:
            raise ValueError(f"record {record_id} has inconsistent strata")
        by_id = table.setdefault(system, {})
        if record_id in by_id:
            raise ValueError(f"duplicate row {system}/{record_id}")
        if row["status"] not in ("ok", "failed"):
            raise ValueError(f"unknown status {row['status']!r} for {system}/{record_id}")
        if row["status"] == "ok" and system in required:
            flags = row.get("flags")
            if not isinstance(flags, dict) or any(not isinstance(flags.get(f), bool) for f in RELIABILITY_FLAGS):
                raise ValueError(f"ok row {system}/{record_id} lacks boolean flags {RELIABILITY_FLAGS}")
            values = [row.get("rougeL"), row.get("gpu_seconds")] + [row.get("faith", {}).get(s) for s in scorers]
            if not all(_finite(v) for v in values):
                raise ValueError(f"ok row {system}/{record_id} has a missing or non-finite score")
        by_id[record_id] = row
    missing = [s for s in required if s not in table]
    if missing:
        raise ValueError(f"no rows for {missing}")
    expected = set(table[required[0]])
    for system in required:
        if set(table[system]) != expected:
            raise ValueError(f"{system} does not cover the same record set as {required[0]}")
    return table, strata


def _values(table, system, key):
    """{record_id: value} over successful rows; key is 'rougeL' or ('faith', scorer)."""
    out = {}
    for record_id, row in table[system].items():
        if row["status"] == "ok":
            out[record_id] = row["faith"][key[1]] if isinstance(key, tuple) else row[key]
    return out


def _common_means(values_by_system):
    """Mean of each system over the records every given system scored (complete cases)."""
    common = set.intersection(*(set(v) for v in values_by_system.values()))
    if not common:
        raise ValueError("no record is scored by every compared system")
    return {s: _mean([v[i] for i in common]) for s, v in values_by_system.items()}


def contrast(a, b, strata, resamples, seed, level):
    """Paired a-b on the records both systems scored: mean, stratified bootstrap interval, p, n."""
    common = sorted(set(a) & set(b))
    if not common:
        raise ValueError("contrast has no record scored by both systems")
    by_stratum = {s: [] for s in STRATA}
    for record_id in common:
        by_stratum[strata[record_id]].append(a[record_id] - b[record_id])
    return {"n": len(common), "mean": _mean([a[i] - b[i] for i in common]),
            **bootstrap(by_stratum, resamples=resamples, seed=seed, level=level)}


def reliability(table, system, limits):
    """Rates over every row of the system (failed rows stay in the denominator)."""
    rows = list(table[system].values())
    n = len(rows)
    rates = {"failed": sum(r["status"] != "ok" for r in rows) / n}
    for flag in RELIABILITY_FLAGS:
        rates[flag] = sum(r["flags"][flag] for r in rows if r["status"] == "ok") / n
    exceeded = sorted(k for k, v in rates.items() if v > limits[k])
    return {"n": n, "rates": rates, "pass": not exceeded, "exceeded": exceeded}


def decide(rows, protocol, resamples=None):
    """Apply the frozen rule once; returns {"label", "trace"}."""
    gates, stats = protocol["gates"], protocol["statistics"]
    valid = protocol.get("valid_scorers")
    if valid is None:
        raise ValueError("protocol is not final: valid_scorers is unset (phase 4 result missing)")
    unknown = sorted(set(valid) - set(gates["g2_scorer_validity"]["scorers"]))
    if unknown:
        raise ValueError(f"valid_scorers lists scorers the protocol does not declare: {unknown}")
    resamples = resamples or stats["resamples"]
    seed, level, alpha = stats["seed"], stats["confidence_level"], stats["alpha"]
    incumbent, candidates, floor = protocol["incumbent"], protocol["candidates"], gates["floor"]
    table, strata = _index(rows, candidates + [floor["control"]], valid)
    trace = {}

    def run(a, b):
        return contrast(a, b, strata, resamples, seed, level)

    def finish(label, chosen=None):
        if chosen is not None:
            vs_floor = run(_values(table, chosen, "rougeL"), _values(table, floor["control"], "rougeL"))
            trace["floor"] = {"vs": floor["control"], **vs_floor,
                              "pass": vs_floor["mean"] >= floor["min_rougeL_advantage"]}
            if not trace["floor"]["pass"]:
                return {"label": "inconclusive", "trace": trace}
        return {"label": label, "trace": trace}

    def label_for(system):
        return "keep:led" if system == incumbent else f"switch:{system}"

    # G1 reliability
    g1 = {c: reliability(table, c, gates["g1_reliability_max_rate"]) for c in candidates}
    trace["g1"] = g1
    survivors = [c for c in candidates if g1[c]["pass"]]
    if not survivors:
        return finish("inconclusive")

    # G2 valid scorers
    trace["g2"] = {"valid_scorers": list(valid)}
    if not valid:
        trace["g2"]["flag"] = "faithfulness_unassessed"
        return finish(label_for(incumbent), incumbent) if incumbent in survivors else finish("inconclusive")

    # G3 faithfulness non-inferiority against the most faithful survivor, per scorer
    delta_f = gates["g3_faithfulness_noninferiority"]["margin_delta_f"]
    faith = {(c, s): _values(table, c, ("faith", s)) for c in survivors for s in valid}
    g3 = {c: {} for c in survivors}
    for scorer in valid:
        means = _common_means({c: faith[(c, scorer)] for c in survivors})
        reference = max(survivors, key=lambda c: means[c])  # equal means resolve to candidate order
        for c in survivors:
            if c == reference:
                g3[c][scorer] = {"reference": True, "fail": False}
                continue
            result = run(faith[(c, scorer)], faith[(reference, scorer)])
            g3[c][scorer] = {"reference_system": reference, **result, "fail": result["low"] < -delta_f}
    trace["g3"] = g3
    survivors = [c for c in survivors if not all(g3[c][s]["fail"] for s in valid)]  # reference always survives

    # G4 quality: the leader wins only if it clears every other survivor by delta_q, Holm-significant
    delta_q = gates["g4_quality"]["margin_delta_q"]
    rouge = {c: _values(table, c, "rougeL") for c in survivors}
    rouge_means = _common_means(rouge)
    leader = max(survivors, key=lambda c: rouge_means[c])
    rivals = [c for c in survivors if c != leader]
    contrasts = {r: run(rouge[leader], rouge[r]) for r in rivals}
    beaten = {}
    for r, p in zip(rivals, holm([contrasts[r]["p_two_sided"] for r in rivals])):
        c = contrasts[r]
        c["p_holm"] = p
        beaten[r] = c["mean"] >= delta_q and p <= alpha and c["low"] > 0
    trace["g4"] = {"survivors": survivors, "leader": leader, "means": rouge_means,
                   "contrasts": contrasts, "beaten": beaten}
    if all(beaten.values()):  # also true for a single survivor
        return finish(label_for(leader), leader)

    # Tie-break: faithfulness, then cost, then incumbent
    tie = [leader] + [r for r in rivals if not beaten[r]]
    trace["tie"] = tie
    tie_faith = {s: _common_means({c: faith[(c, s)] for c in tie}) for s in valid}
    for c in tie:
        if all(tie_faith[s][c] - tie_faith[s][o] > delta_f / 2 for s in valid for o in tie if o != c):
            trace["tie_break"] = {"by": "faithfulness", "chosen": c}
            return finish(label_for(c), c)
    ratio = gates["cost_margin_ratio"]
    cost = _common_means({c: _values(table, c, "gpu_seconds") for c in tie})
    trace["cost_mean_gpu_seconds"] = cost
    for c in tie:
        if all(cost[o] > ratio * cost[c] for o in tie if o != c):
            trace["tie_break"] = {"by": "cost", "chosen": c}
            return finish(label_for(c), c)
    if incumbent in tie:
        trace["tie_break"] = {"by": "incumbent", "chosen": incumbent}
        return finish(label_for(incumbent), incumbent)
    trace["tie_break"] = {"by": "none"}
    return finish("inconclusive")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("scores", type=Path, help="JSONL score rows (one per record x system)")
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.scores.read_text(encoding="utf-8").splitlines() if line.strip()]
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    result = decide(rows, protocol)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(result["label"])


if __name__ == "__main__":
    main()
