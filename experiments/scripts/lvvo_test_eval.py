"""One-time held-out test evaluation for the LVVO fine-tune sub-track (protocol lvvo-ft-261115-v1).

Bookkeeping only; inference and scoring reuse `detection_runner` and `detection_scoring` unchanged:
- the six selected checkpoints come from the training manifest and are hash-checked;
- zero-shot baselines reuse the 03a predictions (all 1,000 LVVO images, hash-checked against the 03a
  manifest) restricted to the test images, so prompts, thresholds and outputs are identical to 03a;
- a lock file written before the first test prediction pins the checkpoints, so the test split is
  predicted once; a resumed session only finishes the same predictions, rescoring reads saved files;
- paired bootstrap resamples split components (the leakage-safe unit of the split).
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Sequence

import numpy as np

from experiments.scripts import detection_runner as dr

MODEL_ADAPTER = {"yolo11n_ft": "yolo", "rtdetr_r18_ft": "rtdetr_hf"}
# Inference precision matches the path that selected the checkpoints on val: the YOLO selection callback
# used YoloAdapter's default fp16, the RT-DETR val scorer ran the model in fp32.
MODEL_HALF = {"yolo11n_ft": True, "rtdetr_r18_ft": False}
BASELINES = ("grounding_dino_base", "florence2_base_ovd")
REFERENCE_BASELINE = "grounding_dino_base"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_sha(path: Path) -> str | dict[str, str]:
    """Same rule as the training manifest: a file hashes to one digest, a directory to {file: digest}."""
    path = Path(path)
    if path.is_dir():
        return {p.name: sha256_file(p) for p in sorted(path.iterdir()) if p.is_file()}
    return sha256_file(path)


def rebase(path: str, run_id: str, root: Path) -> Path:
    """Map a manifest path (absolute on the training runtime) onto `root`, the same run folder elsewhere."""
    parts = PurePosixPath(str(path).replace("\\", "/")).parts
    if run_id not in parts:
        raise ValueError(f"{path} is not inside run {run_id}")
    return Path(root).joinpath(*parts[parts.index(run_id) + 1:])


def candidate_id(model: str, seed: int) -> str:
    return f"{model}_s{seed}"


def selected_checkpoints(train_manifest: dict, run_id: str, root: Path, seeds: Sequence[int]) -> list[dict]:
    """One entry per (model, seed) with its local path and the digest recorded at training time."""
    by_key = {(s["model"], int(s["seed"])): s for s in train_manifest["selected"]}
    expected = {(m, s) for m in MODEL_ADAPTER for s in seeds}
    if set(by_key) != expected:
        raise ValueError(f"training manifest has {sorted(by_key)}, expected {sorted(expected)}")
    out = []
    for model in MODEL_ADAPTER:
        for seed in seeds:
            s = by_key[(model, seed)]
            out.append(dict(id=candidate_id(model, seed), model=model, seed=seed, selected_epoch=s["selected_epoch"],
                            val_map=s["val"]["ap_50_95"], path=rebase(s["path"], run_id, root), sha256=s["sha256"]))
    return out


def verify_checkpoints(ckpts: Iterable[dict]) -> dict[str, bool]:
    return {c["id"]: Path(c["path"]).exists() and checkpoint_sha(c["path"]) == c["sha256"] for c in ckpts}


def make_candidate(ckpt: dict) -> dr.Candidate:
    key = "weights" if MODEL_ADAPTER[ckpt["model"]] == "yolo" else "repo"
    return dr.Candidate(ckpt["id"], f"{ckpt['model']} seed {ckpt['seed']}", "finetuned", "closed",
                        MODEL_ADAPTER[ckpt["model"]], {key: str(ckpt["path"]), "half": MODEL_HALF[ckpt["model"]]},
                        tracks=("D-A",))


def write_or_check_lock(lock_path: Path, ckpts: Sequence[dict], test_ids: Sequence[int]) -> dict:
    """Pin checkpoints and test images before the first test prediction; refuse anything different later."""
    pinned = dict(checkpoints={c["id"]: c["sha256"] for c in ckpts}, test_image_ids=sorted(int(i) for i in test_ids))
    lock_path = Path(lock_path)
    if lock_path.exists():
        lock = json.loads(lock_path.read_text())
        if {k: lock[k] for k in pinned} != pinned:
            raise ValueError("test lock differs: the test split was already predicted with other checkpoints or images")
        return dict(lock, status="resumed")
    lock = dict(pinned, created_utc=datetime.now(timezone.utc).isoformat())
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.write_text(json.dumps(lock, indent=1))
    return dict(lock, status="created")


def check_source_binding(binding_path: Path, digests: dict[str, str], started: bool,
                         amendments: Iterable[dict]) -> str:
    """Bind source digests to the run. After test predictions exist, a change is accepted only when the exact
    (file, old digest -> new digest) is registered under `source_rebinds` in a protocol amendment."""
    binding_path = Path(binding_path)
    if not binding_path.exists():
        binding_path.write_text(json.dumps(digests, indent=2))
        return "bound"
    old = json.loads(binding_path.read_text())
    if old == digests:
        return "unchanged"
    changed = sorted(n for n in set(old) | set(digests) if old.get(n) != digests.get(n))
    registered = {(r["file"], r["from"], r["to"]) for a in amendments for r in a.get("source_rebinds", [])}
    unregistered = [n for n in changed if (n, old.get(n), digests.get(n)) not in registered]
    if started and unregistered:
        raise ValueError(f"source changed after test predictions started, not registered in the protocol: {unregistered}")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    binding_path.with_name(f"{binding_path.stem}-before-{stamp}.json").write_text(json.dumps(old, indent=2))
    binding_path.write_text(json.dumps(digests, indent=2))
    return "rebound:" + ",".join(changed)


def restrict_rows(rows: Iterable[dict], image_ids: Iterable[int]) -> list[dict]:
    keep = set(int(i) for i in image_ids)
    return [r for r in rows if int(r["image_id"]) in keep]


def detection_cache(gt: dict, rows: Sequence[dict], vocabulary: str, taxonomy_map: dict[str, list[str]],
                    image_ids: Sequence[int]):
    """Bootstrap-ready cache with the same label mapping and failure policy as `detection_runner.score_track`
    (failed or missing images keep their GT and contribute no predictions)."""
    from experiments.scripts import detection_scoring as ds
    ids = set(int(i) for i in image_ids)
    name_to_id = {c["name"]: c["id"] for c in gt["categories"]}
    raw = [dict(image_id=r["image_id"], label=d["label"], bbox=d["bbox"], score=d["score"])
           for r in rows if r["ok"] and r["image_id"] in ids for d in r["dets"]]
    if vocabulary == "open":
        mapped = ds.map_open_vocab(raw, taxonomy_map, name_to_id)["preds"]
    else:
        mapped = [dict(image_id=p["image_id"], category_id=name_to_id[p["label"]], bbox=p["bbox"], score=p["score"])
                  for p in raw if p["label"] in name_to_id]
    return ds.DetectionCache(gt, mapped, list(image_ids))


def seed_summary(scores: dict[str, dict], ckpts: Sequence[dict]) -> list[dict]:
    """Mean and SD over seeds of the headline numbers of each fine-tuned model."""
    out = []
    for model in MODEL_ADAPTER:
        vals = [scores[c["id"]]["scored"] for c in ckpts if c["model"] == model]
        row = dict(model=model, seeds=len(vals))
        for key in ("ap_50_95", "ap50", "ap_medium", "ap_large"):
            v = np.array([s[key] for s in vals], dtype=float)
            row[f"{key}_mean"], row[f"{key}_sd"] = float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0
        out.append(row)
    return out


def registered_pairs(seeds: Sequence[int]) -> list[tuple[str, str, str]]:
    """(comparison, a, b) exactly as registered in the protocol, one row per fine-tuned seed."""
    pairs = []
    for s in seeds:
        y, r = candidate_id("yolo11n_ft", s), candidate_id("rtdetr_r18_ft", s)
        pairs += [("yolo11n_ft vs grounding_dino_base", y, REFERENCE_BASELINE),
                  ("rtdetr_r18_ft vs grounding_dino_base", r, REFERENCE_BASELINE),
                  ("rtdetr_r18_ft vs yolo11n_ft", r, y)]
    return pairs


def majority(verdicts: Sequence[str]) -> str:
    """Majority across seeds; without a strict majority the comparison is reported as 'mixed'."""
    counts = {v: verdicts.count(v) for v in set(verdicts)}
    top, n = max(counts.items(), key=lambda kv: kv[1])
    return top if n * 2 > len(verdicts) else "mixed"


def decide_all(series: dict[str, tuple[float, np.ndarray]], seeds: Sequence[int], threshold: float) -> dict[str, Any]:
    """Per-seed paired results with the registered rule, plus the majority decision per comparison."""
    from experiments.scripts import paired_bootstrap as pb
    rows = []
    for comparison, a, b in registered_pairs(seeds):
        res = pb.paired_from_series(series[a], series[b])
        verdict = pb.decide_difference(res, threshold)
        res["map_a"], res["map_b"] = res.pop("a"), res.pop("b")       # the result's a/b are the point estimates
        rows.append(dict(comparison=comparison, system_a=a, system_b=b, verdict=verdict, **res))
    decisions = {}
    for comparison in dict.fromkeys(r["comparison"] for r in rows):
        verdicts = [r["verdict"] for r in rows if r["comparison"] == comparison]
        decisions[comparison] = dict(per_seed=verdicts, majority=majority(verdicts))
    return dict(rows=rows, decisions=decisions)
