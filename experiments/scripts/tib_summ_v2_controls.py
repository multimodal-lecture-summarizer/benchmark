"""Known-answer controls for validating the faithfulness scorers of tib-summ-v2 (dev sources only).

Each control is one claim sentence paired with a dev source. Faithful controls are sentences of the source
(verbatim, or lightly normalized); unfaithful ones are a source sentence made false in one mechanical way
(a name swapped, a number changed, a negation inserted) or a sentence of another dev record. The scorer
under test must separate the two groups (protocol gates.g2_scorer_validity).

Deterministic in the seed. Source text is read here and claims are written to the private controls file;
nothing is printed. Controls are extractive in style, so they cannot show how a scorer treats abstractive
paraphrase; the protocol states that limit.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import random
import re
from pathlib import Path

from experiments.scripts.tib_summary_constructors import split_sentences

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_DIR = ROOT / "experiments/registry/protocols/tib-summ-v2"
RECORDS = ROOT / "research-data/tib-qualification-261019-1703/eda/canonical_records.jsonl.gz"
OUT_DIR = ROOT / "research-data/tib-summ-v2"

FAITHFUL_KINDS = ("verbatim", "normalized")
UNFAITHFUL_KINDS = ("name_swap", "number_swap", "negation", "cross_record")
KINDS = FAITHFUL_KINDS + UNFAITHFUL_KINDS
PER_KIND = 300
MAX_PER_RECORD = 4  # per kind, so no single transcript dominates a kind
MIN_WORDS, MAX_WORDS = 8, 50
MAX_CROSS_OVERLAP = 0.6  # share of a cross-record claim's word types that also occur in the source

NUMBER = re.compile(r"\b\d+(?:[.,]\d+)?\b")
NAME = re.compile(r"\b[A-Z][a-z]{2,}\b")
AUXILIARY = re.compile(r"\b(is|are|was|were|can|will|has|have|does|do|did|should|could|would)\b")
NEGATED = re.compile(r"\b(not|no|never|none|nobody|nothing)\b|n't", re.IGNORECASE)
WORD = re.compile(r"[A-Za-z0-9']+")
PUNCTUATION = re.compile(r"[^\w\s']")


def _words(text: str) -> list[str]:
    return text.split()


def _types(text: str) -> set[str]:
    return {w.lower() for w in WORD.findall(text)}


def candidate_sentences(text: str) -> list[str]:
    """Source sentences long enough to be a claim and short enough for one scoring call."""
    return [s for s in split_sentences(text) if MIN_WORDS <= len(_words(s)) <= MAX_WORDS]


def make_verbatim(sentence, **_):
    return sentence


def make_normalized(sentence, **_):
    return " ".join(PUNCTUATION.sub(" ", sentence.lower()).split())


def make_number_swap(sentence, source, rng, **_):
    """Change one number to a value of the same digit count that does not occur in the source."""
    matches = list(NUMBER.finditer(sentence))
    if not matches:
        return None
    match = rng.choice(matches)
    present = set(NUMBER.findall(source))
    for _ in range(50):
        digits = len(re.sub(r"\D", "", match.group()))
        value = str(rng.randint(10 ** (digits - 1) if digits > 1 else 1, 10 ** digits - 1))
        if value not in present and value != match.group():
            return sentence[:match.start()] + value + sentence[match.end():]
    return None


def make_name_swap(sentence, source, rng, foreign_names, **_):
    """Replace a capitalized word that is not the sentence's first with a name absent from the source."""
    first = sentence.split(None, 1)[0] if sentence.split() else ""
    matches = [m for m in NAME.finditer(sentence) if m.start() > len(first)]
    if not matches:
        return None
    match = rng.choice(matches)
    source_names = set(NAME.findall(source))
    options = [n for n in foreign_names if n not in source_names and n != match.group()]
    if not options:
        return None
    return sentence[:match.start()] + rng.choice(options) + sentence[match.end():]


def make_negation(sentence, **_):
    """Insert 'not' after the first auxiliary; skip sentences that already carry a negation."""
    if NEGATED.search(sentence):
        return None
    match = AUXILIARY.search(sentence)
    if not match:
        return None
    return sentence[:match.end()] + " not" + sentence[match.end():]


MAKERS = {"verbatim": make_verbatim, "normalized": make_normalized, "number_swap": make_number_swap,
          "name_swap": make_name_swap, "negation": make_negation}


def foreign_name_pool(sources: dict[str, str]) -> dict[str, list[str]]:
    """Per record: capitalized words that appear in other records' sources, sorted for determinism."""
    names = {rid: set(NAME.findall(text)) for rid, text in sources.items()}
    pool = {}
    for rid in sources:
        others = set().union(*(n for r, n in names.items() if r != rid)) if len(sources) > 1 else set()
        pool[rid] = sorted(others - names[rid])
    return pool


def _rng(seed: int, kind: str) -> random.Random:
    return random.Random(f"{seed}:{kind}")


def build_controls(sources: dict[str, str], strata: dict[str, str], seed: int, per_kind: int = PER_KIND,
                   max_per_record: int = MAX_PER_RECORD) -> list[dict]:
    """sources: {record_id: transcript text}; strata: {record_id: stratum}. Rows are claim + record, no source text."""
    if len(sources) < 2:
        raise ValueError("need at least two dev sources")
    ids = sorted(sources)
    sentences = {rid: candidate_sentences(sources[rid]) for rid in ids}
    foreign = foreign_name_pool(sources)
    rows = []
    for kind in KINDS:
        rng = _rng(seed, kind)
        slots = [(rid, i) for rid in ids for i in range(len(sentences[rid]))]
        rng.shuffle(slots)
        taken, used = 0, {}
        for rid, index in slots:
            if taken >= per_kind:
                break
            if used.get(rid, 0) >= max_per_record:
                continue
            base = sentences[rid][index]
            if kind == "cross_record":
                partner = rng.choice([r for r in ids if r != rid and strata[r] == strata[rid]] or
                                     [r for r in ids if r != rid])
                if not sentences[partner]:
                    continue
                claim = rng.choice(sentences[partner])
                types = _types(claim)
                if not types or len(types & _types(sources[rid])) / len(types) > MAX_CROSS_OVERLAP:
                    continue
                base_record = partner
            else:
                claim = MAKERS[kind](base, source=sources[rid], rng=rng, foreign_names=foreign[rid])
                base_record = rid
            if not claim or (kind != "verbatim" and claim == base):
                continue
            rows.append({"control_id": f"{kind}:{rid}:{index}", "kind": kind,
                         "label": 1 if kind in FAITHFUL_KINDS else 0, "record_id": rid,
                         "stratum": strata[rid], "claim": claim, "base_record_id": base_record})
            used[rid] = used.get(rid, 0) + 1
            taken += 1
    return rows


def kind_counts(rows) -> dict[str, int]:
    return {kind: sum(1 for r in rows if r["kind"] == kind) for kind in KINDS}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def serialize(rows) -> str:
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)


def load_dev_sources(split_path: Path, records_path: Path = RECORDS):
    """Dev transcripts and strata, with the source hash checked against the qualification ledger value in the file."""
    split = json.loads(Path(split_path).read_text(encoding="utf-8"))
    dev = set(split["dev_ids"])
    sources, hashes = {}, {}
    with gzip.open(records_path, "rt", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["record_id"] in dev:
                sources[row["record_id"]] = row["source_normalized"]
                hashes[row["record_id"]] = row["source_normalized_sha256"]
    missing = dev - set(sources)
    if missing:
        raise SystemExit(f"{len(missing)} dev records missing from the canonical records file")
    for rid, text in sources.items():
        if sha256_bytes(text.encode("utf-8")) != hashes[rid]:
            raise SystemExit(f"source hash mismatch for {rid}")
    return sources, {rid: split["strata"][rid] for rid in sources}, split


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--protocol-dir", type=Path, default=PROTOCOL_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    protocol_path = args.protocol_dir / "protocol.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if protocol.get("scorer_controls", {}).get("controls_sha256"):
        raise SystemExit("controls are already frozen in protocol.json; do not regenerate")
    sources, strata, split = load_dev_sources(args.protocol_dir / "split.json")
    rows = build_controls(sources, strata, protocol["statistics"]["seed"])
    counts = kind_counts(rows)
    if min(counts.values()) < PER_KIND * 0.8:
        raise SystemExit(f"a kind has too few controls: {counts}")
    text = serialize(rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    _write_atomic(args.out_dir / "controls.jsonl", text)
    protocol["scorer_controls"] = {
        "source": "dev records only (split.json dev_ids)",
        "generator": "experiments/scripts/tib_summ_v2_controls.py",
        "generator_sha256": sha256_bytes(Path(__file__).read_bytes().replace(b"\r\n", b"\n")),
        "seed": protocol["statistics"]["seed"],
        "faithful_kinds": list(FAITHFUL_KINDS), "unfaithful_kinds": list(UNFAITHFUL_KINDS),
        "per_kind_target": PER_KIND, "counts": counts,
        "claim_words": [MIN_WORDS, MAX_WORDS], "max_per_record_per_kind": MAX_PER_RECORD,
        "controls_sha256": sha256_bytes(text.encode("utf-8")),
        "scoring_input": "each scorer receives the full dev source and one claim sentence; each package splits "
                         "long sources itself (MiniCheck and AlignScore); the same call is used for candidate "
                         "summaries sentence by sentence, for every candidate",
        "descriptive_agreement_min_rho": 0.3,
        "limits": "extractive-style controls; they do not show how a scorer treats abstractive paraphrase",
    }
    protocol["state"] = "v1_controls_frozen"
    _write_atomic(protocol_path, json.dumps(protocol, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"counts": counts, "controls_sha256": protocol["scorer_controls"]["controls_sha256"]}))


if __name__ == "__main__":
    main()
