import csv
import json
from pathlib import Path

import pytest

from experiments.scripts import lvvo_group_split as gs

REAL = Path(__file__).resolve().parents[1] / "experiments/outputs/dataset_eda/lvvo-1k-four-class/f049217c51c4"
CLASSES = ["Table", "Chart-Graph", "Photographic-image", "Visual-illustration"]


def _write_fixture(folder: Path, n_groups: int = 20, per_group: int = 5, pairs=()) -> None:
    """Synthetic LVVO-like inputs: every group has one box of each class per image."""
    ledger, images, anns = [], [], []
    img_id = 0
    for g in range(n_groups):
        for k in range(per_group):
            img_id += 1
            stem = f"i1_c1_v{g:03d}_i_{k:04d}"
            ledger.append(dict(image_id=img_id, stem=stem, file_name=stem + ".jpg", width=10, height=10,
                               n_boxes=4, group=f"i1/c1/v{g:03d}", sha256="x"))
            images.append(dict(id=img_id, file_name=stem + ".jpg", width=10, height=10))
            for c in range(1, 5):
                anns.append(dict(id=len(anns) + 1, image_id=img_id, category_id=c, bbox=[0, 0, 1, 1]))
    with open(folder / "image_ledger.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ledger[0]))
        w.writeheader()
        w.writerows(ledger)
    with open(folder / "near_duplicate_pairs_dhash4.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["left", "right", "distance", "same_group"])
        for a, b in pairs:
            w.writerow([f"i1_c1_v{a:03d}_i_0000", f"i1_c1_v{b:03d}_i_0000", 3, a == b])
    gt = dict(images=images, annotations=anns,
              categories=[dict(id=i + 1, name=n) for i, n in enumerate(CLASSES)])
    (folder / "lvvo_gt_coco.json").write_text(json.dumps(gt))


def _no_min():
    return {c: 0 for c in CLASSES}


def test_every_image_gets_exactly_one_role(tmp_path):
    _write_fixture(tmp_path)
    s = gs.make_split(tmp_path, test_min=_no_min())
    assert len(s["image_roles"]) == 100
    assert set(s["image_roles"].values()) <= set(gs.ROLES)
    assert sum(v["images"] for v in s["summary"].values()) == 100


def test_near_duplicate_groups_share_a_role(tmp_path):
    _write_fixture(tmp_path, pairs=[(0, 1), (1, 2), (5, 9)])
    s = gs.make_split(tmp_path, test_min=_no_min())
    group_role = {g: c["role"] for c in s["components"].values() for g in c["groups"]}
    assert group_role["i1/c1/v000"] == group_role["i1/c1/v001"] == group_role["i1/c1/v002"]
    assert group_role["i1/c1/v005"] == group_role["i1/c1/v009"]
    assert s["counts"]["components"] == 20 - 3


def test_same_seed_is_deterministic_and_ratios_are_tracked(tmp_path):
    _write_fixture(tmp_path)
    a = gs.make_split(tmp_path, test_min=_no_min())
    b = gs.make_split(tmp_path, test_min=_no_min())
    assert a["image_roles"] == b["image_roles"]
    assert [a["summary"][r]["images"] for r in gs.ROLES] == [60, 20, 20]


def test_giant_component_goes_to_train(tmp_path):
    _write_fixture(tmp_path, pairs=[(i, i + 1) for i in range(5)])  # 6 groups = 30% of images
    s = gs.make_split(tmp_path, test_min=_no_min())
    giant = max(s["components"].values(), key=lambda c: c["images"])
    assert giant["images"] == 30 and giant["role"] == "train"


def test_gate_reports_missing_test_boxes(tmp_path):
    _write_fixture(tmp_path)
    s = gs.make_split(tmp_path, test_min={"Table": 1000})
    assert s["gate_failures"] == ["test Table: 20 < 1000"]


@pytest.mark.skipif(not (REAL / "lvvo_gt_coco.json").exists(), reason="LVVO qualification output not present")
def test_real_lvvo_split_passes_gates_without_leakage():
    s = gs.make_split(REAL)
    assert s["gate_failures"] == []
    assert s["counts"]["images"] == 1000 and s["counts"]["cross_group_pairs"] == 257
    stem_role = {}
    with open(REAL / "image_ledger.csv", newline="") as f:
        for r in csv.DictReader(f):
            stem_role[r["stem"]] = s["image_roles"][r["image_id"]]
    with open(REAL / "near_duplicate_pairs_dhash4.csv", newline="") as f:
        for p in csv.DictReader(f):
            assert stem_role[p["left"]] == stem_role[p["right"]]
