from pathlib import Path

import pytest
from PIL import Image

from experiments.scripts import lvvo_finetune_data as fd

CATS = [dict(id=1, name="Table"), dict(id=2, name="Chart-Graph"),
        dict(id=3, name="Photographic-image"), dict(id=4, name="Visual-illustration")]


def _fixture(tmp_path: Path):
    images, anns = [], []
    for i in range(1, 7):
        name = f"img{i}.jpg"
        Image.new("RGB", (200, 100)).save(tmp_path / name)
        images.append(dict(id=i, file_name=name, width=200, height=100))
        if i != 6:                                   # image 6 has no objects
            anns.append(dict(id=len(anns) + 1, image_id=i, category_id=(i % 4) + 1, bbox=[20, 10, 100, 50],
                             area=5000, iscrowd=0))
    gt = dict(images=images, annotations=anns, categories=list(reversed(CATS)))   # unsorted on purpose
    split = dict(image_roles={"1": "train", "2": "train", "3": "val", "4": "test", "5": "test", "6": "train"})
    return gt, split


def test_class_order_follows_category_id():
    assert fd.class_names(dict(categories=list(reversed(CATS)))) == [c["name"] for c in CATS]


def test_yolo_lines_normalise_and_clip():
    line = fd.yolo_lines([dict(image_id=1, category_id=3, bbox=[20, 10, 100, 50])], 200, 100, {3: 2})[0]
    assert line == "2 0.350000 0.350000 0.500000 0.500000"
    clipped = fd.yolo_lines([dict(image_id=1, category_id=1, bbox=[150, 50, 100, 100])], 200, 100, {1: 0})[0]
    assert clipped == "0 0.875000 0.750000 0.250000 0.500000"
    with pytest.raises(ValueError):
        fd.yolo_lines([dict(image_id=1, category_id=1, bbox=[250, 0, 10, 10])], 200, 100, {1: 0})


def test_yolo_export_writes_train_val_only(tmp_path):
    gt, split = _fixture(tmp_path)
    out = tmp_path / "yolo"
    data_yaml = fd.write_yolo_dataset(gt, split, tmp_path, out)
    assert sorted(p.name for p in (out / "images" / "train").iterdir()) == ["img1.jpg", "img2.jpg", "img6.jpg"]
    assert [p.name for p in (out / "images" / "val").iterdir()] == ["img3.jpg"]
    assert not list(out.rglob("img4*")) and not list(out.rglob("img5*"))          # test never exported
    assert (out / "labels" / "train" / "img6.txt").read_text() == ""               # empty label file kept
    assert fd.count_yolo_boxes(out, "train") == 2 and fd.count_yolo_boxes(out, "val") == 1
    text = data_yaml.read_text()
    assert "  0: Table" in text and "  3: Visual-illustration" in text and "\ntest:" not in text


def test_role_items_and_scoring_rows(tmp_path):
    gt, split = _fixture(tmp_path)
    items = fd.role_items(gt, split, "test", tmp_path)
    assert [it["image_id"] for it in items] == [4, 5]
    rows = fd.scoring_rows(4, [dict(label="Table", bbox=[0, 0, 1, 1], score=0.9),
                               dict(label="person", bbox=[0, 0, 1, 1], score=0.8)], {"Table": 1})
    assert rows == [dict(image_id=4, category_id=1, bbox=[0, 0, 1, 1], score=0.9)]


def test_evaluate_adapter_perfect_predictions(tmp_path):
    pytest.importorskip("pycocotools")
    gt, split = _fixture(tmp_path)
    items = fd.role_items(gt, split, "train", tmp_path)
    names = {c["id"]: c["name"] for c in gt["categories"]}

    class Oracle:
        def __init__(self):
            self.by_path = {str(it["path"]): it for it in items}
            self.calls = 0

        def predict(self, rgb):
            it = items[self.calls]
            self.calls += 1
            return [dict(label=names[a["category_id"]], bbox=a["bbox"], score=1.0) for a in it["annotations"]]

    stats = fd.evaluate_adapter(Oracle(), items, gt)
    assert stats["ap_50_95"] == pytest.approx(1.0)
