"""New dev/test split for the tib-summ-v2 benchmark, drawn from the qualified TIB train pool.

Records are selected from IDs, groups, word counts, eligibility and rights flags only. Exposure files are
regex-scanned for record identifiers; their text is never stored or printed.
A train record is excluded when any earlier work touched it:
  * it is not role-eligible, or its rights do not allow current local use (qualification ledger, rights ledger);
  * it is named in a TIB-related file of v1 (protocols, results, datasets; for notebooks only cell sources and
    outputs that show record text or titles), in a file where a person reviewed records, or in the
    OCR-ablation / dataset-shortlist material, under any of the identifier forms used in this repository:
    train:N, train/N, ('train', N), or its DOI 10.5446/M;
  * it belongs to a multi-record source group (near-duplicate talks), so no group can straddle dev and test
    or reach records used by v1 in another split.
The remaining singleton records are stratified by source length with v1's cutpoints, shuffled with a fixed
seed, and split into test then dev with quotas proportional to the pool.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
from collections import Counter
from pathlib import Path

from experiments.scripts.tib_final523_seal import stratum

ROOT = Path(__file__).resolve().parents[2]
WORKSPACE = ROOT.parent
QUAL = ROOT / "research-data/tib-qualification-261019-1703"
DEV_COHORT = ROOT / "experiments/registry/datasets/tib-text-model-benchmark-v1/qualification-261019-1703/development_cohort.json"
PROTOCOL_DIR = ROOT / "experiments/registry/protocols/tib-summ-v2"
RESULTS_DIR = ROOT / "experiments/registry/results/tib-summ-v2"
LEDGER = QUAL / "qualified_cohort/qualification_ledger.jsonl"
RIGHTS = QUAL / "source_use_ledger.jsonl"
# Files outside the TIB-named trees in which train records were read by a person or printed.
EXPLICIT_SOURCES = (
    QUAL / "historical_reuse_review.jsonl",
    QUAL / "reference_review_packets.jsonl",
    ROOT / "experiments/outputs/rq2_tib_split_audit/cross_split_group_evidence.csv",
    WORKSPACE / "plans/reports/dataset-shortlist-261108-1703-tib-ccc-niche-candidates.csv",
)
# Trees scanned for files whose path names TIB work (other datasets, e.g. IIIT-CVID, reuse 'train/N').
SCANNED_TREES = ("experiments/registry/protocols", "experiments/registry/results",
                 "experiments/registry/datasets", "experiments/notebooks")
TIB_PATH = re.compile(r"tib|rq2|led-ocr", re.IGNORECASE)
SCANNED_SUFFIXES = {".json", ".jsonl", ".csv", ".ipynb", ".md", ".yaml"}
ID_FORMS = (
    re.compile(r"\btrain[:/](\d+)\b"),
    re.compile(r"\(\s*['\"]train['\"]\s*,\s*(\d+)\s*\)"),
)
DOI = re.compile(r"10\.5446/(\d+)")
# A notebook output shows record text when it carries one of the text displays used by the v1 EDA notebooks:
# an abstract_preview column, a full abstract, a transcript excerpt, a title/normalized_value audit table or
# an 'Abstract' column. Plain substrings are not enough: metadata flags such as 'reused_abstract' are no text.
TEXT_SHOWN = re.compile(r"abstract_preview|ABSTRACT \(full\)|TRANSCRIPT excerpt|normalized_value|\bAbstract\b")
STRATA = ("short", "medium", "long")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def ids_sha256(ids) -> str:
    """Hash of the sorted ID list, newline-joined: the value sealed in protocol.json."""
    return sha256_bytes("\n".join(sorted(ids)).encode("utf-8"))


def doi_key(doi: str | None) -> str | None:
    match = DOI.search(doi or "")
    return match.group(1) if match else None


def ids_in_text(text: str, train_by_doi: dict[str, str]) -> set[str]:
    """Train record IDs named in a text, under every identifier form (DOIs mapped through the ledger)."""
    found = set()
    for form in ID_FORMS:
        found |= {f"train:{n}" for n in form.findall(text)}
    return found | {train_by_doi[d] for d in DOI.findall(text) if d in train_by_doi}


def notebook_exposure_text(raw: str) -> str:
    """The parts of a notebook that count as exposure: every cell's source (typed by a person) and every
    output that shows record text or titles. Metadata-only listings (IDs, DOIs, genres, counts) are the
    corpus-level browsing the plan already declares as a limitation, so they do not exclude a record."""
    notebook = json.loads(raw)
    parts = []
    for cell in notebook.get("cells", []):
        parts.append("".join(cell.get("source", "")))
        for output in cell.get("outputs", []):
            shown = "".join(output.get("text", "")) + "".join(
                "".join(v) if isinstance(v, list) else str(v)
                for k, v in output.get("data", {}).items() if k.startswith("text/"))
            if TEXT_SHOWN.search(shown):
                parts.append(shown)
    return "\n".join(parts)


def mentioned_train_ids(paths, train_by_doi: dict[str, str]) -> set[str]:
    """Train record IDs exposed by the files (notebooks: sources and text-showing outputs only)."""
    found = set()
    for path in paths:
        text = Path(path).read_text(encoding="utf-8", errors="ignore")
        if Path(path).suffix == ".ipynb":
            text = notebook_exposure_text(text)
        found |= ids_in_text(text, train_by_doi)
    return found


def exposure_files(root=ROOT, explicit=EXPLICIT_SOURCES) -> list[Path]:
    """Explicit review files plus every TIB-related file in the scanned trees, except tib-summ-v2's own."""
    files = [Path(p) for p in explicit]
    for tree in SCANNED_TREES:
        for path in (Path(root) / tree).rglob("*"):
            relative = str(path.relative_to(root))
            if (path.is_file() and path.suffix in SCANNED_SUFFIXES and TIB_PATH.search(relative)
                    and "tib-summ-v2" not in path.parts):
                files.append(path)
    return files


def quotas(counts: dict[str, int], n: int) -> dict[str, int]:
    """Largest-remainder allocation of n proportional to counts (ties broken by stratum order)."""
    total = sum(counts.values())
    if total == 0:
        raise ValueError("empty pool")
    raw = {s: n * counts[s] / total for s in STRATA}
    out = {s: int(raw[s]) for s in STRATA}
    for s in sorted(STRATA, key=lambda s: (-(raw[s] - out[s]), STRATA.index(s)))[: n - sum(out.values())]:
        out[s] += 1
    return out


def build_split(records, excluded_ids, cutpoints, test_n, dev_n, seed):
    """records: dicts with record_id, split, role_eligible, allowed, group_id, source_words.

    excluded_counts counts every reason that applies (a record may have several); excluded_total is the
    number of distinct train records left out.
    """
    group_sizes = Counter(r["group_id"] for r in records)
    reasons, excluded_total, pool = Counter(), 0, []
    for r in records:
        if r["split"] != "train":
            continue
        applies = [name for name, hit in (
            ("not_role_eligible", not r["role_eligible"]),
            ("rights_not_allowed", not r["allowed"]),
            ("previously_exposed", r["record_id"] in excluded_ids),
            ("multi_record_group", group_sizes[r["group_id"]] > 1),
        ) if hit]
        reasons.update(applies)
        if applies:
            excluded_total += 1
        else:
            pool.append(r)
    by_stratum = {s: [] for s in STRATA}
    for r in sorted(pool, key=lambda r: r["record_id"]):
        by_stratum[stratum(r["source_words"], cutpoints)].append(r["record_id"])
    counts = {s: len(v) for s, v in by_stratum.items()}
    test_q, dev_q = quotas(counts, test_n), quotas(counts, dev_n)
    rng = random.Random(seed)
    test, dev = [], []
    for s in STRATA:
        ids = list(by_stratum[s])
        rng.shuffle(ids)
        if len(ids) < test_q[s] + dev_q[s]:
            raise ValueError(f"stratum {s} has {len(ids)} records, needs {test_q[s] + dev_q[s]}")
        test += ids[: test_q[s]]
        dev += ids[test_q[s]: test_q[s] + dev_q[s]]
    chosen = set(test) | set(dev)
    return {
        "test_ids": sorted(test), "dev_ids": sorted(dev),
        "test_quotas": test_q, "dev_quotas": dev_q, "pool_counts": counts,
        "excluded_counts": dict(sorted(reasons.items())), "excluded_total": excluded_total,
        "strata": {r["record_id"]: stratum(r["source_words"], cutpoints) for r in pool if r["record_id"] in chosen},
    }


def load_records(ledger=LEDGER, rights=RIGHTS):
    """Ledger rows reduced to selection fields (no text), plus {DOI number: train record ID}."""
    allowed = {}
    for line in Path(rights).read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        allowed[r["record_id"]] = bool(r["allowed_for_current_local_use"])
    records, train_by_doi = [], {}
    for line in Path(ledger).read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        records.append({"record_id": r["record_id"], "split": r["split"], "role_eligible": r["role_eligible"],
                        "allowed": allowed.get(r["record_id"], False), "group_id": r["group_id"],
                        "source_words": r["source_words"]})
        key = doi_key(r.get("doi"))
        if r["split"] == "train" and key:
            train_by_doi[key] = r["record_id"]
    return records, train_by_doi


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--protocol-dir", type=Path, default=PROTOCOL_DIR)
    parser.add_argument("--amend", metavar="REASON",
                        help="replace an existing split before any test output exists; REASON goes to amendments")
    args = parser.parse_args()
    protocol_path, split_path = args.protocol_dir / "protocol.json", args.protocol_dir / "split.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    sealed = protocol["split"]["test_ids_sha256"] is not None or split_path.exists()
    if sealed and not args.amend:
        raise SystemExit("a split already exists; rerun with --amend REASON to replace it")
    if args.amend and RESULTS_DIR.exists() and any(RESULTS_DIR.iterdir()):
        raise SystemExit("test results exist; the split can no longer be amended")
    cutpoints = json.loads(DEV_COHORT.read_text(encoding="utf-8"))["source_word_cutpoints"]
    sizes = protocol["sample_size"]
    records, train_by_doi = load_records()
    files = exposure_files()
    exposed = mentioned_train_ids(files, train_by_doi)
    split = build_split(records, exposed, cutpoints, sizes["test_n"], sizes["dev_n"], protocol["statistics"]["seed"])
    split.update({
        "schema_version": 2, "protocol_id": protocol["protocol_id"], "seed": protocol["statistics"]["seed"],
        "source_word_cutpoints": cutpoints, "exposed_train_ids": len(exposed),
        "test_ids_sha256": ids_sha256(split["test_ids"]), "dev_ids_sha256": ids_sha256(split["dev_ids"]),
        "inputs_sha256": {str(p.relative_to(WORKSPACE)).replace("\\", "/"): sha256_bytes(p.read_bytes())
                          for p in (LEDGER, RIGHTS, DEV_COHORT, *files)},
    })
    previous = protocol["split"]["test_ids_sha256"]
    if args.amend:
        protocol["amendments"].append({"what": "split re-sealed", "reason": args.amend,
                                       "previous_test_ids_sha256": previous,
                                       "new_test_ids_sha256": split["test_ids_sha256"]})
    protocol["split"]["test_ids_sha256"] = split["test_ids_sha256"]
    protocol["split"]["dev_ids_sha256"] = split["dev_ids_sha256"]
    protocol["state"] = "v1_split_sealed"
    _write_atomic(split_path, json.dumps(split, indent=2, sort_keys=True) + "\n")
    _write_atomic(protocol_path, json.dumps(protocol, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: split[k] for k in ("test_quotas", "dev_quotas", "pool_counts", "excluded_counts",
                                            "excluded_total", "exposed_train_ids")}))


if __name__ == "__main__":
    main()
