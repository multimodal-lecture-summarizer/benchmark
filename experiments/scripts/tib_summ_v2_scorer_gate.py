"""G2 scorer validity gate of tib-summ-v2 (CPU only): do the faithfulness scorers separate known-faithful
from known-unfaithful controls?

Inputs: controls.jsonl (tib_summ_v2_controls.py) and control_scores.jsonl, one row per (control_id, scorer)
with the scorer's support probability {"control_id", "scorer", "prob"}. Thresholds come from protocol.json
(gates.g2_scorer_validity). A scorer passes when its AUROC is at least min_auroc and the share of faithful
controls scored below flag_threshold is at most max_false_flag_rate_on_faithful_controls.
A scorer with no scores is "not_run": it is not valid and nothing replaces it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_DIR = ROOT / "experiments/registry/protocols/tib-summ-v2"
OUT_DIR = ROOT / "research-data/tib-summ-v2"
DISAGREEMENT_RHO = 0.3  # descriptive only: below this a candidate is reported as "scorers disagree"


def read_jsonl(path) -> list[dict]:
    # Iterate the file: str.splitlines() would also split on U+2028/U+2029 kept unescaped inside JSON strings.
    with Path(path).open(encoding="utf-8", newline="\n") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _prob_ok(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and 0 <= value <= 1


def index_scores(scores: list[dict], controls: list[dict]) -> dict[str, dict[str, float]]:
    """{scorer: {control_id: prob}}; rejects duplicates, unknown controls, non-probabilities, partial coverage."""
    known = {c["control_id"] for c in controls}
    table: dict[str, dict[str, float]] = {}
    for row in scores:
        by_id = table.setdefault(row["scorer"], {})
        if row["control_id"] not in known:
            raise ValueError(f"unknown control {row['control_id']}")
        if row["control_id"] in by_id:
            raise ValueError(f"duplicate score {row['scorer']}/{row['control_id']}")
        if not _prob_ok(row["prob"]):
            raise ValueError(f"invalid probability for {row['scorer']}/{row['control_id']}: {row['prob']!r}")
        by_id[row["control_id"]] = float(row["prob"])
    for scorer, by_id in table.items():
        if len(by_id) != len(known):
            raise ValueError(f"{scorer} scored {len(by_id)} of {len(known)} controls")
    return table


def evaluate_scorer(controls: list[dict], probs: dict[str, float], g2: dict) -> dict:
    labels = [c["label"] for c in controls]
    values = [probs[c["control_id"]] for c in controls]
    if len(set(labels)) < 2:
        raise ValueError("controls need both faithful and unfaithful rows")
    auroc = float(roc_auc_score(labels, values))
    faithful = [v for v, y in zip(values, labels) if y == 1]
    false_flags = sum(1 for v in faithful if v < g2["flag_threshold"]) / len(faithful)
    by_kind = {}
    for kind in sorted({c["kind"] for c in controls}):
        group = [probs[c["control_id"]] for c in controls if c["kind"] == kind]
        flagged = sum(1 for v in group if v < g2["flag_threshold"]) / len(group)
        by_kind[kind] = {"n": len(group), "mean_prob": sum(group) / len(group), "share_flagged": flagged}
    passes = auroc >= g2["min_auroc"] and false_flags <= g2["max_false_flag_rate_on_faithful_controls"]
    return {"status": "pass" if passes else "fail", "auroc": auroc, "false_flag_rate": false_flags,
            "n_controls": len(controls), "by_kind": by_kind}


def evaluate(controls: list[dict], scores: list[dict], g2: dict) -> dict:
    table = index_scores(scores, controls)
    report = {name: (evaluate_scorer(controls, table[name], g2) if name in table
                     else {"status": "not_run"}) for name in g2["scorers"]}
    extra = sorted(set(table) - set(g2["scorers"]))
    if extra:
        raise ValueError(f"scores for scorers not named in the protocol: {extra}")
    return {"scorers": report, "valid_scorers": [n for n, r in report.items() if r["status"] == "pass"]}


def scorer_agreement(rows: list[dict], scorers: list[str], min_rho: float = DISAGREEMENT_RHO) -> dict:
    """Descriptive: Spearman between two scorers over each system's per-record mean support.

    rows: {"system", "record_id", "faith": {scorer: float}}. Never changes a label: G3 already needs both
    scorers to fail a candidate.
    """
    if len(scorers) != 2:
        raise ValueError("agreement is defined for exactly two scorers")
    out = {}
    for system in sorted({r["system"] for r in rows}):
        pairs = [(r["faith"][scorers[0]], r["faith"][scorers[1]]) for r in rows
                 if r["system"] == system and all(_prob_ok(r.get("faith", {}).get(s)) for s in scorers)]
        rho = None
        if len(pairs) >= 3:
            value = spearmanr([p[0] for p in pairs], [p[1] for p in pairs])[0]
            rho = None if value != value else float(value)
        out[system] = {"n": len(pairs), "rho": rho, "scorers_disagree": rho is not None and rho < min_rho}
    return out


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--protocol-dir", type=Path, default=PROTOCOL_DIR)
    parser.add_argument("--controls", type=Path, default=OUT_DIR / "controls.jsonl")
    parser.add_argument("--scores", type=Path, default=OUT_DIR / "control_scores.jsonl")
    parser.add_argument("--out", type=Path, default=OUT_DIR / "scorer_gate.json")
    parser.add_argument("--write-protocol", action="store_true",
                        help="record valid_scorers in protocol.json (once, before any test output)")
    args = parser.parse_args()
    protocol_path = args.protocol_dir / "protocol.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    frozen = protocol.get("scorer_controls", {}).get("controls_sha256")
    if sha256_file(args.controls) != frozen:
        raise SystemExit("controls.jsonl does not match the hash frozen in protocol.json")
    report = evaluate(read_jsonl(args.controls), read_jsonl(args.scores), protocol["gates"]["g2_scorer_validity"])
    report.update({"protocol_id": protocol["protocol_id"], "controls_sha256": frozen,
                   "scores_sha256": sha256_file(args.scores)})
    _write_atomic(args.out, json.dumps(report, indent=2, sort_keys=True) + "\n")
    if args.write_protocol:
        if protocol["valid_scorers"] is not None:
            raise SystemExit("valid_scorers is already recorded; it is written once")
        protocol["valid_scorers"] = report["valid_scorers"]
        protocol["scorer_controls"]["gate_sha256"] = sha256_file(args.out)
        protocol["state"] = "v1_scorers_validated"
        _write_atomic(protocol_path, json.dumps(protocol, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({n: {k: r.get(k) for k in ("status", "auroc", "false_flag_rate")}
                      for n, r in report["scorers"].items()}))


if __name__ == "__main__":
    main()
