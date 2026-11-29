"""YOLO11n fine-tune on LVVO with checkpoint selection by the study's own scorer.

Ultralytics trains and applies its own early stopping (patience). After every saved epoch a callback
scores the just-written `last.pt` (EMA weights) on val with `detection_scoring` through the 03a
`YoloAdapter`, logs the result to `val_history.json` and copies the best one to `selected.pt`.
So both fine-tuned models are selected by the same metric, not by Ultralytics' fitness.
All state lives in the run folder, so a disconnected Colab session resumes from `last.pt`.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from experiments.scripts import lvvo_finetune_data as fd

YOLO_TRAIN = dict(imgsz=640, epochs=100, patience=20, batch=16, fliplr=0.0)


def _history(path: Path) -> list[dict]:
    return json.loads(path.read_text()) if path.exists() else []


class SessionDeadline(Exception):
    """Raised from the epoch-end callback to stop a session; last.pt (with optimizer) is already saved."""


def make_selection_callback(run_dir: Path, val_items: list[dict], gt: dict, device: str,
                            deadline: float | None = None):
    import time
    from experiments.scripts import detection_runner as dr
    hist_path, selected = run_dir / "val_history.json", run_dir / "weights" / "selected.pt"

    def on_model_save(trainer):
        try:
            _score_epoch(trainer)
        finally:
            last_epoch = int(trainer.epoch) + 1 >= trainer.epochs
            if deadline is not None and time.time() >= deadline and not last_epoch \
                    and not getattr(trainer, "stop", False):
                raise SessionDeadline(f"paused after epoch {int(trainer.epoch)}")

    def _score_epoch(trainer):
        history = _history(hist_path)
        epoch = int(trainer.epoch)
        if any(h["epoch"] == epoch for h in history):        # resumed run re-saving an already scored epoch
            return
        adapter = dr.YoloAdapter(weights=str(trainer.last), device=device)
        adapter.load()
        stats = fd.evaluate_adapter(adapter, val_items, gt)
        adapter.close()
        best = max((h["ap_50_95"] for h in history), default=-1.0)
        history.append(dict(epoch=epoch, **stats))
        if stats["ap_50_95"] > best:
            shutil.copyfile(trainer.last, selected)
        hist_path.write_text(json.dumps(history, indent=1))
        print(f"[select] epoch {epoch}: val mAP {stats['ap_50_95']:.4f} (best so far {max(best, stats['ap_50_95']):.4f})")

    return on_model_save


def train_seed(data_yaml: Path, project: Path, seed: int, val_items: list[dict], gt: dict,
               init: str = "yolo11n.pt", device: str = "cuda", deadline: float | None = None,
               **overrides) -> dict:
    """Train one seed, resuming from last.pt if a previous session stopped early.

    `deadline` (epoch seconds) splits training across sessions: after the epoch that crosses it is saved
    and scored, the call returns `status="paused"`; calling again later resumes with `resume=True`.
    """
    from ultralytics import YOLO
    name = f"yolo11n_ft_seed{seed}"
    run_dir = Path(project) / name
    done_path, last = run_dir / "done.json", run_dir / "weights" / "last.pt"
    if done_path.exists():
        return json.loads(done_path.read_text())
    resume = last.exists()
    model = YOLO(str(last) if resume else init)
    model.add_callback("on_model_save", make_selection_callback(run_dir, val_items, gt, device, deadline))
    try:
        if resume:
            print(f"[resume] yolo seed {seed} from {last}")
            model.train(resume=True)
        else:
            args = {**YOLO_TRAIN, **overrides}
            model.train(data=str(data_yaml), project=str(project), name=name, exist_ok=True, seed=seed,
                        deterministic=True, device=0 if device == "cuda" else device, **args)
    except SessionDeadline as stop:
        print(f"[yolo seed {seed}] {stop}; run again to resume")
        history = _history(run_dir / "val_history.json")
        return dict(model="yolo11n_ft", seed=seed, status="paused", epochs_run=len(history),
                    best_val=max((h["ap_50_95"] for h in history), default=None))
    history = _history(run_dir / "val_history.json")
    best = max(history, key=lambda h: h["ap_50_95"])
    summary = dict(model="yolo11n_ft", seed=seed, status="done", selected=str(run_dir / "weights" / "selected.pt"),
                   selected_epoch=best["epoch"], val=best, epochs_run=len(history))
    done_path.write_text(json.dumps(summary, indent=1))
    return summary
