"""Claim scoring for tib-summ-v2 with the two protocol scorers; shared by the scorer-validation and the dev/test runs.

An item is {"<id_field>", "record_id", "claim"}; its source is the full transcript of the record. Each
scorer maps (source, claims) to one support probability per claim. Scores are appended one row at a time
to a JSONL file so an interrupted Colab session resumes without rescoring. Only the loaders need GPU
packages (imported lazily); everything else is plain Python and tested without a model.
"""
from __future__ import annotations

import gzip
import hashlib
import json
from importlib import metadata
from pathlib import Path

SCORERS = ("minicheck_roberta_large", "alignscore_large")


def read_jsonl(path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    # Iterate the file: str.splitlines() would also split on U+2028/U+2029 kept unescaped inside JSON strings.
    with path.open(encoding="utf-8", newline="\n") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_sources(records_path, record_ids) -> dict[str, str]:
    """Transcripts of the wanted records, each checked against its recorded SHA-256."""
    wanted, sources = set(record_ids), {}
    with gzip.open(records_path, "rt", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["record_id"] in wanted:
                text = row["source_normalized"]
                if hashlib.sha256(text.encode("utf-8")).hexdigest() != row["source_normalized_sha256"]:
                    raise ValueError(f"source hash mismatch for {row['record_id']}")
                sources[row["record_id"]] = text
    missing = wanted - set(sources)
    if missing:
        raise ValueError(f"{len(missing)} records missing from {records_path}")
    return sources


def pending(items, done: set, id_field: str):
    return [i for i in items if i[id_field] not in done]


def score_items(items, sources, scorer_name, score_claims, out_path, id_field="control_id", on_row=None) -> int:
    """Score every item not yet in out_path for this scorer; returns the number scored in this call."""
    done = {r[id_field] for r in read_jsonl(out_path) if r["scorer"] == scorer_name}
    count = 0
    with Path(out_path).open("a", encoding="utf-8", newline="\n") as handle:
        for item in pending(items, done, id_field):
            prob = float(score_claims(sources[item["record_id"]], [item["claim"]])[0])
            row = {id_field: item[id_field], "scorer": scorer_name, "prob": prob}
            handle.write(json.dumps(row) + "\n")
            handle.flush()
            count += 1
            if on_row:
                on_row(count, row)
    return count


PRECISIONS = ("fp32", "fp16")
# Acceptance of fp16 against the fp32 control scores, declared before the first fp16 run.
FP16_MAX_FLAG_DISAGREEMENT = 0.01
FP16_MAX_MEAN_ABS_DIFF = 0.01


def with_precision(score_claims, precision: str, autocast=None):
    """score_claims run under fp16 autocast, or unchanged for fp32. The scorer's code and weights are untouched.

    Both packages loop over (source, claim) pairs internally, so passing more claims per call saves nothing;
    the time is in the forward passes, which autocast speeds up.
    """
    if precision not in PRECISIONS:
        raise ValueError(f"unknown precision {precision!r}")
    if precision == "fp32":
        return score_claims

    def run(source, claims):
        context = autocast
        if context is None:
            import torch
            context = lambda: torch.autocast("cuda", dtype=torch.float16)
        with context():
            return score_claims(source, claims)

    return run


def check_sample(items: list[dict], per_kind: int, id_field: str = "control_id") -> list[dict]:
    """A fixed subset of the controls (the same on every run): per_kind of each kind, by hashed id."""
    chosen = []
    for kind in sorted({i["kind"] for i in items}):
        group = sorted((i for i in items if i["kind"] == kind),
                       key=lambda i: hashlib.sha256(i[id_field].encode("utf-8")).hexdigest())
        chosen += group[:per_kind]
    return chosen


def compare_scores(reference_rows: list[dict], new_rows: list[dict], threshold: float,
                   id_field: str = "control_id") -> dict:
    """Per scorer in new_rows: how far its probabilities and flags are from the reference run on the same ids."""
    reference = {(r["scorer"], r[id_field]): r["prob"] for r in reference_rows}
    by_scorer: dict[str, list[tuple[float, float]]] = {}
    for row in new_rows:
        key = (row["scorer"], row[id_field])
        if key not in reference:
            raise ValueError(f"no reference score for {key[0]}/{key[1]}")
        by_scorer.setdefault(row["scorer"], []).append((reference[key], row["prob"]))
    report = {}
    for scorer, pairs in sorted(by_scorer.items()):
        diffs = [abs(a - b) for a, b in pairs]
        disagree = sum((a < threshold) != (b < threshold) for a, b in pairs) / len(pairs)
        mean = sum(diffs) / len(diffs)
        report[scorer] = {"n": len(pairs), "mean_abs_diff": mean, "max_abs_diff": max(diffs),
                          "flag_disagreement": disagree,
                          "equivalent": disagree <= FP16_MAX_FLAG_DISAGREEMENT and mean <= FP16_MAX_MEAN_ABS_DIFF}
    return report


def _version(package: str):
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def load_minicheck(device: str = "cuda:0"):
    """MiniCheck roberta-large, as in v1."""
    from minicheck.minicheck import MiniCheck
    name = "roberta-large"
    try:
        scorer = MiniCheck(model_name=name, cache_dir="./ckpts")
    except TypeError:
        scorer = MiniCheck(model_name=name, device=device, cache_dir="./ckpts")

    def score_claims(source, claims):
        _, probs, _, _ = scorer.score(docs=[source] * len(claims), claims=list(claims))
        return [float(p) for p in probs]

    return score_claims, {"package": _version("minicheck"), "model_name": name}


def ensure_transformers_adamw() -> bool:
    """Newer transformers dropped AdamW, which the AlignScore package imports for training only.

    Aliasing it to torch's AdamW lets the package import; inference, weights and decision rule are untouched.
    Returns True when the alias was added.
    """
    import torch
    import transformers
    if hasattr(transformers, "AdamW"):
        return False
    transformers.AdamW = torch.optim.AdamW
    return True


def patch_alignscore_checkpoint_loading(model_class=None) -> dict:
    """Make AlignScore's `BERTAlignModel(...).load_from_checkpoint(...)` work under pytorch-lightning 2.x.

    The package calls the classmethod on an instance, which Lightning 2 rejects. Lightning 1 ran it as a class
    call that built a fresh model from the checkpoint's saved hyperparameters; calling it on the class does
    the same. If a recent torch refuses the checkpoint under weights_only loading, the load is retried once
    with weights_only=False (the checkpoint is the scorer's published weights). Returns a state dict, shared
    across repeated patching, so the receipt can say which path ran.
    """
    if model_class is None:
        from alignscore.model import BERTAlignModel as model_class
    current = model_class.load_from_checkpoint
    if getattr(current, "compat_state", None) is not None:
        return current.compat_state
    state = {"patched_instance_call": True, "weights_only_false_retry": False}

    def load(checkpoint_path, **kwargs):
        try:
            return current(checkpoint_path=checkpoint_path, **kwargs)
        except Exception as exc:
            if "weights_only" not in str(exc) and "Unsupported global" not in str(exc):
                raise
            state["weights_only_false_retry"] = True
            return current(checkpoint_path=checkpoint_path, weights_only=False, **kwargs)

    load.compat_state = state
    model_class.load_from_checkpoint = staticmethod(load)
    return state


def load_alignscore(device: str = "cuda:0"):
    """AlignScore-large (roberta-large head, nli_sp mode); the checkpoint commit is recorded."""
    ensure_transformers_adamw()
    from alignscore import AlignScore
    compat = patch_alignscore_checkpoint_loading()
    from huggingface_hub import HfApi, hf_hub_download
    repo, checkpoint = "yzha/AlignScore", "AlignScore-large.ckpt"
    path = hf_hub_download(repo, checkpoint)
    scorer = AlignScore(model="roberta-large", batch_size=16, device=device, ckpt_path=path,
                        evaluation_mode="nli_sp")

    def score_claims(source, claims):
        return [float(p) for p in scorer.score(contexts=[source] * len(claims), claims=list(claims))]

    return score_claims, {"package": _version("alignscore"), "checkpoint": f"{repo}/{checkpoint}",
                          "repo_sha": HfApi().model_info(repo).sha, "compat": compat}


LOADERS = {"minicheck_roberta_large": load_minicheck, "alignscore_large": load_alignscore}


def load_scorers(names=SCORERS):
    """({name: (score_claims, info)}, {name: error}); a scorer that cannot load is reported, never replaced."""
    available, errors = {}, {}
    for name in names:
        try:
            available[name] = LOADERS[name]()
        except Exception as exc:
            errors[name] = f"{type(exc).__name__}: {exc}"
    return available, errors
