"""From generated rows to rule-ready score rows (CPU): claim export, ROUGE-L, per-summary faithfulness.

  generated rows --claims_from_rows--> claims.jsonl --(scoring notebook, both scorers)--> claim scores
  claim scores + ROUGE-L + flags --score_rows--> one row per (record, system) in the shape tib_summ_v2_rule reads.

A summary's faithfulness for one scorer is the mean support probability of the sentences of its delivered
text at the primary cap. Sentences are split with the same splitter as the scorer controls.
"""
from __future__ import annotations

import math

from experiments.scripts.tib_summary_constructors import split_sentences

ID_FIELD = "item_id"


def claims_from_rows(rows: list[dict], cap: int) -> list[dict]:
    """One claim per sentence of each ok row's delivered text at `cap`; item_id = '<key>#<index>'."""
    items = []
    for row in rows:
        if row["status"] != "ok":
            continue
        for index, sentence in enumerate(split_sentences(row["delivered"][str(cap)])):
            items.append({ID_FIELD: f"{row['key']}#{index}", "record_id": row["record_id"], "claim": sentence})
    return items


def rows_at_selected(rows: list[dict], selection: dict) -> list[dict]:
    """Candidate rows at each candidate's selected length parameter: all the dev SD needs.

    Other grid values and the CPU controls would only add scoring time. `selection` is dev_selection.json's
    "selection"; a candidate without a selected value is an error, not a silent omission.
    """
    chosen = {system: entry["selected"] for system, entry in selection.items()}
    missing = sorted(s for s, v in chosen.items() if v is None)
    if missing:
        raise ValueError(f"no selected parameter for {missing}")
    return [r for r in rows if r["system"] in chosen and r["param"] == chosen[r["system"]]]


def rows_for_test(rows: list[dict], protocol: dict) -> tuple[list[dict], set[str]]:
    """The test rows to score and the systems that need faithfulness.

    Every candidate at its selected parameter and every control gets a score row. Faithfulness is needed for
    what the rule requires: the candidates and the floor control (its input check rejects an ok row without it).
    """
    selected = protocol["selected_parameters"]
    wanted = {**selected, **{c: None for c in protocol["controls"]}}
    kept = [r for r in rows if r["system"] in wanted and r["param"] == wanted[r["system"]]]
    faithful = set(protocol["candidates"]) | {protocol["gates"]["floor"]["control"]}
    missing = sorted(set(wanted) - {r["system"] for r in kept})
    if missing:
        raise ValueError(f"the test outputs have no rows for {missing}")
    return kept, faithful


def faith_by_key(claim_scores: list[dict], scorers: list[str], items: list[dict]) -> dict[str, dict[str, float]]:
    """{row key: {scorer: mean probability}}; every claim must be scored by every scorer."""
    expected: dict[str, set] = {}
    for item in items:
        expected.setdefault(item[ID_FIELD].rsplit("#", 1)[0], set()).add(item[ID_FIELD])
    probs: dict[str, dict[str, dict[str, float]]] = {}
    for s in claim_scores:
        probs.setdefault(s["scorer"], {})[s[ID_FIELD]] = s["prob"]
    out: dict[str, dict[str, float]] = {}
    for key, ids in expected.items():
        out[key] = {}
        for scorer in scorers:
            missing = ids - set(probs.get(scorer, {}))
            if missing:
                raise ValueError(f"{scorer} has no score for {len(missing)} claim(s) of {key}")
            out[key][scorer] = math.fsum(probs[scorer][i] for i in ids) / len(ids)
    return out


def _write_jsonl(path, rows) -> None:
    import json
    from pathlib import Path
    text = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)
    Path(path).write_text(text, encoding="utf-8", newline="\n")


def main():
    """claims: dev_outputs.jsonl -> dev_claims.jsonl.  rows: + claim scores -> dev_score_rows.jsonl (private files)."""
    import argparse
    import gzip
    import json
    from pathlib import Path

    from experiments.scripts import tib_summ_v2_generate as gen
    from experiments.scripts import tib_summ_v2_scoring as sc

    data = Path(__file__).resolve().parents[2] / "research-data/tib-summ-v2"
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("step", choices=("claims", "rows"))
    parser.add_argument("--set", choices=("dev", "test"), default="dev", dest="id_set",
                        help="test: candidates and controls from test_outputs.jsonl; nothing but counts is printed")
    parser.add_argument("--outputs", type=Path)
    parser.add_argument("--claims", type=Path)
    parser.add_argument("--claim-scores", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--records", type=Path,
                        default=data.parent / "tib-qualification-261019-1703/eda/canonical_records.jsonl.gz")
    parser.add_argument("--selection", type=Path, default=data / "dev_selection.json")
    args = parser.parse_args()
    protocol = gen.load_protocol()
    primary, _ = gen.word_caps(protocol)
    for name, suffix in (("outputs", "outputs"), ("claims", "claims"), ("claim_scores", "claim_scores")):
        if getattr(args, name) is None:
            setattr(args, name, data / f"{args.id_set}_{suffix}.jsonl")
    latest = list(gen.latest_rows(gen.read_rows(args.outputs)).values())
    if args.id_set == "test":
        rows, faithful = rows_for_test(latest, protocol)
    else:
        from experiments.scripts.tib_summ_v2_dev_report import selected_parameters
        chosen = selected_parameters(protocol, args.selection)
        print("scoring at:", chosen)
        rows = rows_at_selected(latest, {s: {"selected": v} for s, v in chosen.items()})
        faithful = set(chosen)
    if args.step == "claims":
        scored = [r for r in rows if r["system"] in faithful]
        items = claims_from_rows(scored, primary)
        _write_jsonl(args.out or args.claims, items)
        print(len(items), "claims from", sum(r["status"] == "ok" for r in scored), "summaries")
        return
    scorers = protocol["valid_scorers"]
    items = sc.read_jsonl(args.claims)
    faith = faith_by_key(sc.read_jsonl(args.claim_scores), scorers, items)
    wanted = {r["record_id"] for r in rows}
    references = {}
    with gzip.open(args.records, "rt", encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            if record["record_id"] in wanted:
                references[record["record_id"]] = record["reference_normalized"]
    out = score_rows(rows, primary, references, faith, scorers, faithful_systems=faithful)
    _write_jsonl(args.out or data / f"{args.id_set}_score_rows.jsonl", out)
    print(len(out), "score rows;", sum(r["status"] == "ok" for r in out), "ok")


def rouge_l(reference: str, hypothesis: str) -> float:
    """ROUGE-L F1 with stemming, as in the v1 benchmark."""
    from rouge_score.rouge_scorer import RougeScorer
    return float(RougeScorer(["rougeL"], use_stemmer=True).score(reference, hypothesis)["rougeL"].fmeasure)


def score_rows(rows: list[dict], cap: int, references: dict[str, str], faith: dict[str, dict[str, float]],
               scorers: list[str], rouge=rouge_l, faithful_systems: set[str] | None = None) -> list[dict]:
    """Rows in the shape of tib_summ_v2_rule, with the system's `param` kept so one system's grid values can be told apart."""
    out = []
    for row in rows:
        base = {"record_id": row["record_id"], "system": row["system"], "stratum": row["stratum"],
                "status": row["status"], "param": row["param"]}
        if row["status"] != "ok":
            out.append(base)
            continue
        needs_faith = faithful_systems is None or row["system"] in faithful_systems
        scores = faith.get(row["key"])
        if needs_faith and scores is None:  # a delivered text without sentences cannot be scored
            raise ValueError(f"no faithfulness for {row['key']}")
        out.append({**base, "flags": {k: row["flags"][k] for k in ("no_eos", "repetition", "underfill")},
                    "rougeL": rouge(references[row["record_id"]], row["delivered"][str(cap)]),
                    "faith": {s: scores[s] for s in scorers} if needs_faith else {},
                    "gpu_seconds": row["gpu_seconds"]})
    return out


if __name__ == "__main__":
    main()
