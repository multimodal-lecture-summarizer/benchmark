"""Leakage-safe train/val/test split of LVVO 1k for the detector fine-tune study.

Images are never split individually. The unit is a *component*: author video tokens
(`i.../c.../v...`) joined by union-find whenever two frames from different tokens are
dHash near-duplicates (Hamming <= 4). Merging only ever enlarges a component, so it is
conservative without manual pair review. Components are then assigned greedily to
train/val/test so that per-class box counts and image counts track the target ratios.
Components holding Table boxes (the rarest class) are placed first.

Inputs come from the 03a qualification output (archive SHA-256 f049217c...):
`image_ledger.csv`, `near_duplicate_pairs_dhash4.csv`, `lvvo_gt_coco.json`.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROLES = ("train", "val", "test")
DEFAULT_RATIOS = {"train": 0.6, "val": 0.2, "test": 0.2}
DEFAULT_SEED = 20261115
# Minimum boxes per class in test; Table has only 93 boxes in total, hence the lower floor.
DEFAULT_TEST_MIN = {"Table": 15, "Chart-Graph": 20, "Photographic-image": 20, "Visual-illustration": 20}
GIANT_FRACTION = 0.20  # a component larger than this share of images goes to train


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class UnionFind:
    def __init__(self, items):
        self.parent = {x: x for x in items}

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            # Keep the lexicographically smallest root so output is deterministic.
            lo, hi = sorted((ra, rb))
            self.parent[hi] = lo


def load_inputs(folder: Path) -> tuple[list[dict], list[dict], dict]:
    with open(folder / "image_ledger.csv", newline="", encoding="utf-8") as f:
        ledger = list(csv.DictReader(f))
    with open(folder / "near_duplicate_pairs_dhash4.csv", newline="", encoding="utf-8") as f:
        pairs = list(csv.DictReader(f))
    gt = json.loads((folder / "lvvo_gt_coco.json").read_text(encoding="utf-8"))
    return ledger, pairs, gt


def build_components(ledger: list[dict], pairs: list[dict]) -> dict[str, list[str]]:
    """Return component root -> sorted list of author video tokens."""
    stem_to_group = {r["stem"]: r["group"] for r in ledger}
    uf = UnionFind(sorted(set(stem_to_group.values())))
    for p in pairs:
        ga, gb = stem_to_group[p["left"]], stem_to_group[p["right"]]
        if ga != gb:
            uf.union(ga, gb)
    comps: dict[str, list[str]] = defaultdict(list)
    for g in sorted(uf.parent):
        comps[uf.find(g)].append(g)
    return dict(comps)


def component_stats(ledger: list[dict], gt: dict, comps: dict[str, list[str]]) -> dict[str, dict]:
    """Per component: image ids and box counts per class name."""
    cat = {c["id"]: c["name"] for c in gt["categories"]}
    group_to_comp = {g: root for root, gs in comps.items() for g in gs}
    img_comp = {int(r["image_id"]): group_to_comp[r["group"]] for r in ledger}
    stats = {root: {"groups": gs, "image_ids": [], "boxes": Counter()} for root, gs in comps.items()}
    for img_id, root in sorted(img_comp.items()):
        stats[root]["image_ids"].append(img_id)
    for a in gt["annotations"]:
        stats[img_comp[a["image_id"]]]["boxes"][cat[a["category_id"]]] += 1
    return stats


def _cost(counts: dict[str, Counter], totals: Counter, ratios: dict[str, float]) -> float:
    """Squared relative deviation of every role/feature from its target share."""
    return sum(((counts[r][f] - ratios[r] * totals[f]) / totals[f]) ** 2
               for r in ROLES for f in totals if totals[f])


def assign(stats: dict[str, dict], class_names: list[str], ratios: dict[str, float],
           seed: int) -> dict[str, str]:
    feats = lambda s: Counter({**s["boxes"], "_images": len(s["image_ids"])})  # noqa: E731
    totals = Counter()
    for s in stats.values():
        totals.update(feats(s))
    n_images = totals["_images"]

    roots = sorted(stats)
    random.Random(seed).shuffle(roots)  # seed only breaks ties in the stable sort below
    roots.sort(key=lambda r: (-stats[r]["boxes"].get("Table", 0), -len(stats[r]["image_ids"])))

    counts = {r: Counter() for r in ROLES}
    role_of: dict[str, str] = {}
    for root in roots:
        f = feats(stats[root])
        if len(stats[root]["image_ids"]) > GIANT_FRACTION * n_images:
            best = "train"
        else:
            best, best_cost = None, None
            for role in ROLES:
                counts[role].update(f)
                c = _cost(counts, totals, ratios)
                counts[role].subtract(f)
                if best_cost is None or c < best_cost - 1e-12:
                    best, best_cost = role, c
        counts[best].update(f)
        role_of[root] = best
    return role_of


def summarise(stats, role_of, class_names) -> dict[str, dict]:
    out = {r: {"components": 0, "groups": 0, "images": 0, "boxes": {c: 0 for c in class_names}} for r in ROLES}
    for root, role in role_of.items():
        s = stats[root]
        out[role]["components"] += 1
        out[role]["groups"] += len(s["groups"])
        out[role]["images"] += len(s["image_ids"])
        for c in class_names:
            out[role]["boxes"][c] += s["boxes"].get(c, 0)
    return out


def check_gates(summary: dict, test_min: dict[str, int]) -> list[str]:
    failures = [f"test {c}: {summary['test']['boxes'][c]} < {m}"
                for c, m in test_min.items() if summary["test"]["boxes"][c] < m]
    failures += [f"val {c}: 0 boxes" for c, n in summary["val"]["boxes"].items() if n == 0]
    return failures


def make_split(folder: Path, seed: int = DEFAULT_SEED, ratios: dict[str, float] | None = None,
               test_min: dict[str, int] | None = None) -> dict[str, Any]:
    ratios = ratios or DEFAULT_RATIOS
    test_min = test_min or DEFAULT_TEST_MIN
    ledger, pairs, gt = load_inputs(folder)
    class_names = [c["name"] for c in sorted(gt["categories"], key=lambda c: c["id"])]
    comps = build_components(ledger, pairs)
    stats = component_stats(ledger, gt, comps)
    role_of = assign(stats, class_names, ratios, seed)
    summary = summarise(stats, role_of, class_names)
    image_roles = {str(i): role_of[root] for root, s in stats.items() for i in s["image_ids"]}
    sizes = sorted((len(s["image_ids"]) for s in stats.values()), reverse=True)
    return {
        "name": "lvvo-ft-split-261115",
        "claim_label": "model-held-out, reference previously inspected",
        "unit": "component = author video tokens joined by cross-token dHash<=4 pairs (union-find)",
        "seed": seed,
        "ratios": ratios,
        "test_min_boxes": test_min,
        "giant_component_fraction": GIANT_FRACTION,
        "inputs": {name: sha256_file(folder / name) for name in
                   ("image_ledger.csv", "near_duplicate_pairs_dhash4.csv", "lvvo_gt_coco.json")},
        "counts": {
            "images": len(ledger), "groups": len({r["group"] for r in ledger}), "components": len(comps),
            "dhash_pairs": len(pairs), "cross_group_pairs": sum(p["same_group"] == "False" for p in pairs),
            "largest_components_images": sizes[:5],
        },
        "summary": summary,
        "gate_failures": check_gates(summary, test_min),
        "components": {root: {"role": role_of[root], "groups": s["groups"], "images": len(s["image_ids"]),
                              "boxes": dict(s["boxes"])} for root, s in sorted(stats.items())},
        "image_roles": image_roles,
    }


def main() -> None:
    here = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", type=Path,
                    default=here / "outputs/dataset_eda/lvvo-1k-four-class/f049217c51c4")
    ap.add_argument("--output", type=Path, default=here / "registry/datasets/lvvo-ft-split-261115.json")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = ap.parse_args()
    split = make_split(args.input, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # LF endings so the frozen hash does not depend on the platform or git autocrlf.
    args.output.write_text(json.dumps(split, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"counts": split["counts"], "summary": split["summary"],
                      "gate_failures": split["gate_failures"]}, indent=1))
    if split["gate_failures"]:
        raise SystemExit("class-coverage gate failed; do not freeze this split")


if __name__ == "__main__":
    main()
