"""Dev-run report of tib-summ-v2 (CPU only): length-parameter selection, ROUGE SD and sample size.

Dev results never select a model. Two separate steps, so ROUGE cannot influence the parameter choice:
  * select_params reads only reliability flags (underfill, repetition, failures);
  * paired_sd and required_n read per-record scores and write the SD that re-checks the sample size.

Parameter rule (protocol tuned_on_dev.selection_criterion): among the grid values whose repetition rate stays
within the G1 limit, take the lowest underfill rate; ties go to the smaller value. A candidate with no value
inside the repetition limit gets no selection and is reported for a decision.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

from scipy.stats import norm

from experiments.scripts import tib_summ_v2_generate as gen
from experiments.scripts.tib_summ_v2_rule import reliability

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_DIR = ROOT / "experiments/registry/protocols/tib-summ-v2"
OUT_DIR = ROOT / "research-data/tib-summ-v2"


def variant_table(rows: list[dict], grid: dict[str, list] | None = None) -> dict[str, dict[str, dict]]:
    """{'system@param': {record_id: row}} from the latest row per key.

    With `grid` ({system: values}), every grid value of a system is restricted to the records all of its values
    cover. After the rest phase the selected value covers more records than the others; the comparison between
    values must stay on the common records. The per-value `n` in the report shows how many that is.
    """
    table: dict[str, dict[str, dict]] = {}
    for row in gen.latest_rows(rows).values():
        table.setdefault(f"{row['system']}@{row['param']}", {})[row["record_id"]] = row
    for system, values in (grid or {}).items():
        names = [f"{system}@{v}" for v in values]
        if not all(n in table for n in names):
            continue
        common = set.intersection(*(set(table[n]) for n in names))
        for n in names:
            table[n] = {rid: r for rid, r in table[n].items() if rid in common}
    return table


def select_params(rows: list[dict], protocol: dict) -> dict:
    """Per candidate: the chosen grid value, or None with a reason, plus every value's rates."""
    candidates = protocol["candidates"]  # a candidate excluded at dev may still have smoke rows: not reported
    table = variant_table(rows, {s: gen.grid_values(protocol, s) for s in candidates})
    limits = protocol["gates"]["g1_reliability_max_rate"]
    result = {}
    for system in candidates:
        grid = gen.grid_values(protocol, system)
        entries = {}
        for value in grid:
            name = f"{system}@{value}"
            if name in table:
                entries[value] = reliability(table, name, limits)
        if len(entries) != len(grid):
            result[system] = {"selected": None, "reason": "grid not fully run", "values": {}}
            continue
        eligible = [v for v in grid if entries[v]["rates"]["repetition"] <= limits["repetition"]]
        values = {str(v): {"n": e["n"], **e["rates"]} for v, e in entries.items()}
        if not eligible:
            result[system] = {"selected": None, "reason": "no grid value within the repetition limit", "values": values}
            continue
        best = min(eligible, key=lambda v: (entries[v]["rates"]["underfill"], v))
        n = entries[best]["n"]
        others = sorted(entries[v]["rates"]["underfill"] for v in eligible if v != best)
        # How decisive the choice is, in records: gap to the runner-up and room left under the repetition limit.
        margin = {"underfill_gap_records": round((others[0] - entries[best]["rates"]["underfill"]) * n, 2) if others else None,
                  "repetition_headroom_records": round((limits["repetition"] - entries[best]["rates"]["repetition"]) * n, 2)}
        result[system] = {"selected": best, "reason": "lowest underfill within the repetition limit",
                          "values": values, "margin": margin}
    return result


def selected_parameters(protocol: dict, selection_path: Path | None = None) -> dict:
    """{candidate: length parameter} to score: the protocol's recorded choice once it exists, else the dev report's.

    The protocol wins because its choice may amend the criterion's (BART runs at 384, the criterion gave 0).
    """
    if protocol.get("selected_parameters"):
        return dict(protocol["selected_parameters"])
    chosen = json.loads(Path(selection_path).read_text(encoding="utf-8"))["selection"]
    return {s: e["selected"] for s, e in chosen.items()}


def paired_sd(values_a: dict[str, float], values_b: dict[str, float]) -> dict:
    """SD of the per-record difference a - b over the records both scored."""
    ids = sorted(set(values_a) & set(values_b))
    if len(ids) < 3:
        raise ValueError("need at least three common records")
    diffs = [values_a[i] - values_b[i] for i in ids]
    mean = math.fsum(diffs) / len(diffs)
    sd = math.sqrt(math.fsum((d - mean) ** 2 for d in diffs) / (len(diffs) - 1))
    return {"n": len(ids), "mean_diff": mean, "sd": sd}


def required_n(sd: float, margin: float, alpha_one_sided: float = 0.025, contrasts: int = 2,
               power: float = 0.8) -> int:
    """Records needed to detect a difference of `margin` with Holm-adjusted one-sided alpha over `contrasts`."""
    if sd < 0 or margin <= 0 or contrasts < 1:
        raise ValueError("invalid sample-size inputs")
    z = norm.ppf(1 - alpha_one_sided / contrasts) + norm.ppf(power)
    return math.ceil((z * sd / margin) ** 2)


def sample_size_check(sd_by_metric: dict[str, float], protocol: dict, contrasts: int | None = None) -> dict:
    """Required n for ROUGE-L (delta_q) and faithfulness (delta_f) against the planned test_n.

    contrasts defaults to the leader's G4 contrasts: one fewer than the number of candidates.
    """
    contrasts = len(protocol["candidates"]) - 1 if contrasts is None else contrasts
    gates = protocol["gates"]
    margins = {"rougeL": gates["g4_quality"]["margin_delta_q"],
               "faithfulness": gates["g3_faithfulness_noninferiority"]["margin_delta_f"]}
    planned = protocol["sample_size"]["test_n"]
    out = {}
    for metric, sd in sd_by_metric.items():
        need = required_n(sd, margins[metric], contrasts=contrasts)
        out[metric] = {"sd": sd, "margin": margins[metric], "required_n": need, "planned_n": planned,
                       "sufficient": need <= planned}
    return out


def sd_by_metric(score_rows: list[dict], selected: dict[str, object], scorers: list[str]) -> dict:
    """Largest paired SD between any two candidates, per metric, at each candidate's selected parameter.

    score_rows: tib_summ_v2_score_rows rows ({system, param, record_id, status, rougeL, faith}). The maximum over
    pairs (and scorers, for faithfulness) is the conservative input to the sample-size check.
    """
    by_system: dict[str, dict[str, dict]] = {}
    for row in score_rows:
        if row["status"] == "ok" and row["system"] in selected and row["param"] == selected[row["system"]]:
            by_system.setdefault(row["system"], {})[row["record_id"]] = row
    systems = sorted(by_system)
    if len(systems) < 2:
        raise ValueError("need scored rows for at least two candidates at their selected parameters")
    detail: dict[str, dict] = {"rougeL": {}, **{f"faith:{s}": {} for s in scorers}}
    for i, a in enumerate(systems):
        for b in systems[i + 1:]:
            pair = f"{a}|{b}"
            detail["rougeL"][pair] = paired_sd({k: r["rougeL"] for k, r in by_system[a].items()},
                                               {k: r["rougeL"] for k, r in by_system[b].items()})
            for s in scorers:
                detail[f"faith:{s}"][pair] = paired_sd({k: r["faith"][s] for k, r in by_system[a].items()},
                                                       {k: r["faith"][s] for k, r in by_system[b].items()})
    # Only n and SD are kept: a mean difference would show which candidate scores higher before the test run.
    detail = {metric: {pair: {"n": d["n"], "sd": d["sd"]} for pair, d in group.items()} for metric, group in detail.items()}
    top = {"rougeL": max(d["sd"] for d in detail["rougeL"].values()),
           "faithfulness": max(d["sd"] for key, group in detail.items() if key.startswith("faith:")
                               for d in group.values())}
    return {"max_sd": top, "pairs": detail}


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--outputs", type=Path, default=OUT_DIR / "dev_outputs.jsonl")
    parser.add_argument("--out", type=Path, default=OUT_DIR / "dev_selection.json")
    parser.add_argument("--protocol-dir", type=Path, default=PROTOCOL_DIR)
    parser.add_argument("--scores", type=Path, help="score rows (JSONL, tib_summ_v2_score_rows) to compute the SD and n; "
                        "the only step that reads ROUGE, after dev_selection.json exists")
    parser.add_argument("--sd-out", type=Path, default=OUT_DIR / "dev_sd.json")
    args = parser.parse_args()
    protocol = gen.load_protocol(args.protocol_dir / "protocol.json")
    if args.scores:
        selected = {s: v for s, v in selected_parameters(protocol, args.out).items() if v is not None}
        scorers = protocol["valid_scorers"]
        sd = sd_by_metric(gen.read_rows(args.scores), selected, scorers)
        sd["sample_size"] = sample_size_check(sd["max_sd"], protocol)
        _write_atomic(args.sd_out, json.dumps(sd, indent=2, sort_keys=True) + "\n")
        print(json.dumps(sd["sample_size"], indent=1))
        return
    selection = select_params(gen.read_rows(args.outputs), protocol)
    _write_atomic(args.out, json.dumps({"selection": selection}, indent=2, sort_keys=True) + "\n")
    for system, entry in selection.items():
        print(system, "->", entry["selected"], "|", entry["reason"], "|", entry.get("margin", ""))
        for value, rates in entry["values"].items():
            print("   ", value, {k: round(v, 3) for k, v in rates.items() if k != "n"}, "n =", rates["n"])


if __name__ == "__main__":
    main()
