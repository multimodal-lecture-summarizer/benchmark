"""Data preparation for the LVVO detector fine-tune study (protocol lvvo-ft-261115-v1).

Shared by the YOLO and RT-DETR training code:
- `role_items` returns (image_id, path, annotations) for one split role, read from the frozen manifest.
- `write_yolo_dataset` exports train/val to the Ultralytics layout. Test images are never written,
  so the training runtime cannot see them.
- `scoring_rows` turns adapter outputs into the `category_id` rows that `detection_scoring` expects.

Class order is the GT `categories` order sorted by id; it is used for YOLO class indices,
the YOLO `names` list and the RT-DETR `id2label`, so a label name always maps back to the same GT id.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any, Iterable

TRAIN_ROLES = ("train", "val")


def load_split(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def class_names(gt: dict) -> list[str]:
    return [c["name"] for c in sorted(gt["categories"], key=lambda c: c["id"])]


def ids_for(split: dict, role: str) -> list[int]:
    return sorted(int(i) for i, r in split["image_roles"].items() if r == role)


def role_items(gt: dict, split: dict, role: str, image_root: Path) -> list[dict]:
    """Images of one role with their GT boxes (COCO xywh pixels, original category ids)."""
    wanted = set(ids_for(split, role))
    anns: dict[int, list[dict]] = {i: [] for i in wanted}
    for a in gt["annotations"]:
        if a["image_id"] in wanted:
            anns[a["image_id"]].append(a)
    return [dict(image_id=im["id"], path=Path(image_root) / im["file_name"], width=im["width"],
                 height=im["height"], annotations=anns[im["id"]])
            for im in sorted(gt["images"], key=lambda im: im["id"]) if im["id"] in wanted]


def yolo_lines(annotations: Iterable[dict], width: int, height: int, cat_index: dict[int, int]) -> list[str]:
    """COCO xywh pixel boxes -> YOLO 'cls cx cy w h' normalised to [0, 1] (clipped to the image)."""
    lines = []
    for a in annotations:
        x, y, w, h = a["bbox"]
        x0, y0 = max(0.0, x), max(0.0, y)
        x1, y1 = min(float(width), x + w), min(float(height), y + h)
        if x1 <= x0 or y1 <= y0:
            raise ValueError(f"degenerate box {a['bbox']} in image {a['image_id']}")
        cx, cy = (x0 + x1) / 2 / width, (y0 + y1) / 2 / height
        lines.append(f"{cat_index[a['category_id']]} {cx:.6f} {cy:.6f} {(x1 - x0) / width:.6f} {(y1 - y0) / height:.6f}")
    return lines


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    try:
        os.symlink(src.resolve(), dst)
    except (OSError, NotImplementedError):
        shutil.copyfile(src, dst)


def write_yolo_dataset(gt: dict, split: dict, image_root: Path, out_dir: Path) -> Path:
    """Write images/{train,val} + labels/{train,val} + data.yaml; return the data.yaml path."""
    names = class_names(gt)
    cat_index = {c["id"]: i for i, c in enumerate(sorted(gt["categories"], key=lambda c: c["id"]))}
    out_dir = Path(out_dir)
    for role in TRAIN_ROLES:
        (out_dir / "images" / role).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / role).mkdir(parents=True, exist_ok=True)
        for item in role_items(gt, split, role, image_root):
            src = item["path"]
            _link_or_copy(src, out_dir / "images" / role / src.name)
            lines = yolo_lines(item["annotations"], item["width"], item["height"], cat_index)
            (out_dir / "labels" / role / f"{src.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
    yaml_lines = [f"path: {out_dir.resolve().as_posix()}", "train: images/train", "val: images/val",
                  f"nc: {len(names)}", "names:"] + [f"  {i}: {n}" for i, n in enumerate(names)]
    data_yaml = out_dir / "data.yaml"
    data_yaml.write_text("\n".join(yaml_lines) + "\n")
    return data_yaml


def count_yolo_boxes(out_dir: Path, role: str) -> int:
    return sum(len([l for l in p.read_text().splitlines() if l.strip()])
               for p in (Path(out_dir) / "labels" / role).glob("*.txt"))


def scoring_rows(image_id: int, dets: list[dict], name_to_id: dict[str, int]) -> list[dict]:
    """Adapter detections {label, bbox, score} -> pycocotools rows; unknown labels are dropped."""
    return [dict(image_id=image_id, category_id=name_to_id[d["label"]], bbox=d["bbox"], score=d["score"])
            for d in dets if d["label"] in name_to_id]


def evaluate_adapter(adapter, items: list[dict], gt: dict) -> dict[str, float]:
    """Val/test score with the same predict path and scorer used by the 03a runner."""
    from experiments.scripts import detection_runner as dr
    from experiments.scripts import detection_scoring as ds
    name_to_id = {c["name"]: c["id"] for c in gt["categories"]}
    preds = []
    for item in items:
        preds += scoring_rows(item["image_id"], adapter.predict(dr.load_rgb(item["path"])), name_to_id)
    return ds.coco_summary(gt, preds, image_ids=[it["image_id"] for it in items])
