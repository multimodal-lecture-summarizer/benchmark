"""RT-DETR-R18vd fine-tune on LVVO with Hugging Face transformers (protocol lvvo-ft-261115-v1).

A plain PyTorch loop instead of `Trainer`, because the protocol needs two learning rates
(backbone / rest), selection by the study's own val scorer and early stopping on that score.
Val is scored every epoch through the 03a `RtDetrHfAdapter` predict path, so selection and the
later test run use identical post-processing. The best epoch is saved with `save_pretrained`
(model + processor), which the 03a adapter loads directly. `state.pt` holds everything needed
to resume after a Colab disconnect.
"""
from __future__ import annotations

import json
import random
import shutil
from pathlib import Path

import numpy as np

from experiments.scripts import lvvo_finetune_data as fd

RTDETR_TRAIN = dict(repo="PekingU/rtdetr_r18vd", max_epochs=100, patience=15, batch=8, lr_head=1e-4,
                    lr_backbone=1e-5, weight_decay=1e-4, grad_clip_norm=0.1, fp16=True,
                    zoom_out_prob=0.5, zoom_out_min_scale=0.75, num_workers=2)
PAD_RGB = (114, 114, 114)


def seed_everything(seed: int) -> None:
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def zoom_out(image, annotations: list[dict], scale: float, offset: tuple[float, float]):
    """Shrink the image by `scale` and paste it on a same-size gray canvas at `offset` (pixels).

    Boxes are transformed with it, so geometry stays exact. This is the protocol's "scale" augmentation:
    no flip (slides carry text) and no crop (no box is ever cut).
    """
    from PIL import Image
    w, h = image.size
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    canvas = Image.new("RGB", (w, h), PAD_RGB)
    ox, oy = offset
    canvas.paste(image.resize((nw, nh)), (int(ox), int(oy)))
    sx, sy = nw / w, nh / h
    moved = [{**a, "bbox": [a["bbox"][0] * sx + int(ox), a["bbox"][1] * sy + int(oy),
                            a["bbox"][2] * sx, a["bbox"][3] * sy],
              "area": a["bbox"][2] * sx * a["bbox"][3] * sy} for a in annotations]
    return canvas, moved


class LvvoDetectionDataset:
    """Items from `fd.role_items` -> (PIL image, {'image_id', 'annotations'}) with 0-based category ids."""

    def __init__(self, items: list[dict], cat_index: dict[int, int], train: bool, cfg: dict):
        self.items, self.cat_index, self.train, self.cfg = items, cat_index, train, cfg
        self.jitter = None
        if train:
            from torchvision.transforms import ColorJitter
            self.jitter = ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        from PIL import Image
        item = self.items[idx]
        with Image.open(item["path"]) as im:
            image = im.convert("RGB")
        anns = [dict(bbox=list(map(float, a["bbox"])), category_id=self.cat_index[a["category_id"]],
                     area=float(a["bbox"][2] * a["bbox"][3]), iscrowd=0) for a in item["annotations"]]
        if self.train:
            image = self.jitter(image)
            if random.random() < self.cfg["zoom_out_prob"]:
                s = random.uniform(self.cfg["zoom_out_min_scale"], 1.0)
                w, h = image.size
                image, anns = zoom_out(image, anns, s, (random.uniform(0, w * (1 - s)), random.uniform(0, h * (1 - s))))
        return image, dict(image_id=item["image_id"], annotations=anns)


def make_collate(processor):
    def collate(batch):
        images, targets = zip(*batch)
        enc = processor(images=list(images), annotations=list(targets), return_tensors="pt")
        return dict(pixel_values=enc["pixel_values"], labels=enc["labels"])
    return collate


def build_model(gt: dict, repo: str):
    from transformers import RTDetrForObjectDetection, RTDetrImageProcessor
    names = fd.class_names(gt)
    id2label = {i: n for i, n in enumerate(names)}
    model = RTDetrForObjectDetection.from_pretrained(
        repo, num_labels=len(names), id2label=id2label, label2id={n: i for i, n in id2label.items()},
        ignore_mismatched_sizes=True)
    return model, RTDetrImageProcessor.from_pretrained(repo)


def param_groups(model, lr_head: float, lr_backbone: float, weight_decay: float) -> list[dict]:
    backbone, rest = [], []
    for name, p in model.named_parameters():
        if p.requires_grad:
            (backbone if ".backbone." in f".{name}" else rest).append(p)
    if not backbone:
        raise ValueError("no backbone parameters found; check the RT-DETR parameter names")
    return [dict(params=backbone, lr=lr_backbone, weight_decay=weight_decay),
            dict(params=rest, lr=lr_head, weight_decay=weight_decay)]


def val_score(model, processor, val_items: list[dict], gt: dict, device: str) -> dict[str, float]:
    import torch
    from experiments.scripts import detection_runner as dr
    adapter = dr.RtDetrHfAdapter(repo="(in-memory)", device=device, half=False)
    adapter.model, adapter.processor, adapter._torch = model.eval(), processor, torch
    adapter.id2label = model.config.id2label
    return fd.evaluate_adapter(adapter, val_items, gt)


def train_seed(gt: dict, train_items: list[dict], val_items: list[dict], out_dir: Path, seed: int,
               device: str = "cuda", deadline: float | None = None, **overrides) -> dict:
    """Train one seed with early stopping on val mAP@[.50:.95]; resumable from `state.pt`.

    `deadline` (epoch seconds) splits training across sessions: after the epoch that crosses it is
    saved, the call returns `status="paused"`; calling again later resumes from the next epoch.
    """
    import time
    import torch
    cfg = {**RTDETR_TRAIN, **overrides}
    run_dir = Path(out_dir) / f"rtdetr_r18_ft_seed{seed}"
    best_dir, state_path, done_path = run_dir / "selected", run_dir / "state.pt", run_dir / "done.json"
    if done_path.exists():
        return json.loads(done_path.read_text())
    run_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(seed)

    model, processor = build_model(gt, cfg["repo"])
    model.to(device)
    cat_index = {c["id"]: i for i, c in enumerate(sorted(gt["categories"], key=lambda c: c["id"]))}
    optimizer = torch.optim.AdamW(param_groups(model, cfg["lr_head"], cfg["lr_backbone"], cfg["weight_decay"]))
    use_amp = cfg["fp16"] and device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    history, start_epoch, best, stale = [], 0, -1.0, 0
    if state_path.exists():
        # Load on CPU: torch.set_rng_state only accepts a CPU ByteTensor; load_state_dict moves
        # model and optimizer tensors to the parameters' device itself.
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])
        optimizer.load_state_dict(st["optimizer"])
        scaler.load_state_dict(st["scaler"])
        history, start_epoch, best, stale = st["history"], st["epoch"] + 1, st["best"], st["stale"]
        random.setstate(st["py_rng"]); np.random.set_state(st["np_rng"]); torch.set_rng_state(st["torch_rng"])
        print(f"[resume] seed {seed} from epoch {start_epoch}, best {best:.4f}")

    loader = torch.utils.data.DataLoader(
        LvvoDetectionDataset(train_items, cat_index, True, cfg), batch_size=cfg["batch"], shuffle=True,
        collate_fn=make_collate(processor), num_workers=cfg["num_workers"],
        generator=torch.Generator().manual_seed(seed * 1000 + start_epoch),
        worker_init_fn=lambda w: (random.seed(seed * 1000 + start_epoch + w), np.random.seed(seed * 1000 + start_epoch + w)))

    for epoch in range(start_epoch, cfg["max_epochs"]):
        if stale >= cfg["patience"]:
            break
        model.train()
        losses = []
        for batch in loader:
            labels = [{k: v.to(device) for k, v in t.items()} for t in batch["labels"]]
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                loss = model(pixel_values=batch["pixel_values"].to(device), labels=labels).loss
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip_norm"])
            scaler.step(optimizer)
            scaler.update()
            losses.append(loss.item())
        with torch.no_grad():
            stats = val_score(model, processor, val_items, gt, device)
        history.append(dict(epoch=epoch, train_loss=float(np.mean(losses)), **stats))
        if stats["ap_50_95"] > best:
            best, stale = stats["ap_50_95"], 0
            tmp = run_dir / "selected.tmp"
            shutil.rmtree(tmp, ignore_errors=True)
            model.save_pretrained(tmp)
            processor.save_pretrained(tmp)
            shutil.rmtree(best_dir, ignore_errors=True)
            tmp.rename(best_dir)
        else:
            stale += 1
        tmp_state = state_path.with_suffix(".tmp")          # write then rename: a disconnect never leaves a torn file
        torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                        history=history, epoch=epoch, best=best, stale=stale, py_rng=random.getstate(),
                        np_rng=np.random.get_state(), torch_rng=torch.get_rng_state()), tmp_state)
        tmp_state.replace(state_path)
        (run_dir / "val_history.json").write_text(json.dumps(history, indent=1))
        print(f"[rtdetr seed {seed}] epoch {epoch}: loss {history[-1]['train_loss']:.3f} "
              f"val mAP {stats['ap_50_95']:.4f} best {best:.4f} stale {stale}")
        if deadline is not None and time.time() >= deadline and stale < cfg["patience"] \
                and epoch + 1 < cfg["max_epochs"]:
            print(f"[rtdetr seed {seed}] paused after epoch {epoch}; run again to resume")
            return dict(model="rtdetr_r18_ft", seed=seed, status="paused", epochs_run=len(history), best_val=best)

    selected = max(history, key=lambda h: h["ap_50_95"])
    stop = "early_stopping" if stale >= cfg["patience"] else "max_epochs"
    still_rising = stop == "max_epochs" and selected["epoch"] >= cfg["max_epochs"] - 3
    summary = dict(model="rtdetr_r18_ft", seed=seed, status="done", selected=str(best_dir), selected_epoch=selected["epoch"],
                   val=selected, epochs_run=len(history), stop_reason=stop,
                   limit_val_still_rising_at_max_epochs=still_rising, config=cfg)
    done_path.write_text(json.dumps(summary, indent=1))
    state_path.unlink(missing_ok=True)                  # optimizer state is large and no longer needed
    return summary
