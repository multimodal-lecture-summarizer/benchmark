import json

import numpy as np
import pytest

from experiments.scripts import lvvo_test_eval as te

RUN = "lvvo-ft-261115-v1"


def _manifest(tmp_path):
    selected = []
    for model, sub in (("yolo11n_ft", "yolo/yolo11n_ft_seed{}/weights/selected.pt"), ("rtdetr_r18_ft", "rtdetr/rtdetr_r18_ft_seed{}/selected")):
        for seed in (0, 1, 2):
            local = tmp_path / RUN / sub.format(seed)
            if model == "yolo11n_ft":
                local.parent.mkdir(parents=True, exist_ok=True)
                local.write_bytes(f"yolo{seed}".encode())
            else:
                local.mkdir(parents=True, exist_ok=True)
                (local / "model.safetensors").write_bytes(f"rt{seed}".encode())
                (local / "config.json").write_text("{}")
            selected.append(dict(model=model, seed=seed, selected_epoch=seed, val=dict(ap_50_95=0.5),
                                 path=f"/content/drive/MyDrive/DetTrack/{RUN}/{sub.format(seed)}",
                                 sha256=te.checkpoint_sha(local)))
    return dict(selected=selected)


def test_rebase_maps_training_paths_onto_another_root(tmp_path):
    p = te.rebase(f"/content/drive/MyDrive/DetTrack/{RUN}/yolo/x/weights/selected.pt", RUN, tmp_path)
    assert p == tmp_path / "yolo" / "x" / "weights" / "selected.pt"
    with pytest.raises(ValueError):
        te.rebase("/elsewhere/selected.pt", RUN, tmp_path)


def test_checkpoints_are_verified_against_the_training_manifest(tmp_path):
    ckpts = te.selected_checkpoints(_manifest(tmp_path), RUN, tmp_path / RUN, [0, 1, 2])
    assert [c["id"] for c in ckpts][:2] == ["yolo11n_ft_s0", "yolo11n_ft_s1"] and len(ckpts) == 6
    assert all(te.verify_checkpoints(ckpts).values())
    (tmp_path / RUN / "rtdetr/rtdetr_r18_ft_seed1/selected/model.safetensors").write_bytes(b"changed")
    checks = te.verify_checkpoints(ckpts)
    assert checks["rtdetr_r18_ft_s1"] is False and sum(checks.values()) == 5


def test_missing_job_in_manifest_is_rejected(tmp_path):
    m = _manifest(tmp_path)
    m["selected"] = m["selected"][:-1]
    with pytest.raises(ValueError):
        te.selected_checkpoints(m, RUN, tmp_path / RUN, [0, 1, 2])


def test_candidates_use_the_selection_precision(tmp_path):
    ckpts = te.selected_checkpoints(_manifest(tmp_path), RUN, tmp_path / RUN, [0, 1, 2])
    yolo, rtdetr = te.make_candidate(ckpts[0]), te.make_candidate(ckpts[3])
    assert (yolo.adapter, yolo.vocabulary, yolo.params["half"]) == ("yolo", "closed", True)
    assert (rtdetr.adapter, rtdetr.params["half"]) == ("rtdetr_hf", False) and "repo" in rtdetr.params


def test_lock_pins_checkpoints_and_images(tmp_path):
    ckpts = [dict(id="a", sha256="1"), dict(id="b", sha256={"m": "2"})]
    lock = tmp_path / "test_lock.json"
    assert te.write_or_check_lock(lock, ckpts, [3, 1, 2])["status"] == "created"
    assert te.write_or_check_lock(lock, ckpts, [1, 2, 3])["status"] == "resumed"
    with pytest.raises(ValueError):
        te.write_or_check_lock(lock, [dict(id="a", sha256="9"), ckpts[1]], [1, 2, 3])
    with pytest.raises(ValueError):
        te.write_or_check_lock(lock, ckpts, [1, 2])


def test_source_binding_blocks_unregistered_changes_after_start(tmp_path):
    b = tmp_path / "source-code-identity.json"
    assert te.check_source_binding(b, {"f.py": "old"}, False, []) == "bound"
    assert te.check_source_binding(b, {"f.py": "old"}, True, []) == "unchanged"
    with pytest.raises(ValueError):
        te.check_source_binding(b, {"f.py": "new"}, True, [])
    rebind = [dict(source_rebinds=[dict(file="f.py", **{"from": "old", "to": "new"})])]
    assert te.check_source_binding(b, {"f.py": "new"}, True, rebind) == "rebound:f.py"
    assert json.loads(b.read_text()) == {"f.py": "new"}


def test_registered_pairs_and_majority():
    pairs = te.registered_pairs([0, 1, 2])
    assert len(pairs) == 9 and pairs[2] == ("rtdetr_r18_ft vs yolo11n_ft", "rtdetr_r18_ft_s0", "yolo11n_ft_s0")
    assert te.majority(["a_better", "a_better", "indistinguishable"]) == "a_better"
    assert te.majority(["a_better", "b_better", "indistinguishable"]) == "mixed"


def test_decide_all_applies_the_registered_rule():
    n = 200
    big = (0.60, np.full(n, 0.60) + np.linspace(-0.01, 0.01, n))
    base = (0.10, np.full(n, 0.10) + np.linspace(-0.01, 0.01, n)[::-1])
    close = (0.605, np.full(n, 0.605) + np.linspace(-0.05, 0.05, n))
    series = {"grounding_dino_base": base}
    for s in (0, 1, 2):
        series[f"yolo11n_ft_s{s}"] = big
        series[f"rtdetr_r18_ft_s{s}"] = close
    out = te.decide_all(series, [0, 1, 2], 0.02)
    assert out["decisions"]["yolo11n_ft vs grounding_dino_base"]["majority"] == "a_better"
    assert out["decisions"]["rtdetr_r18_ft vs yolo11n_ft"]["majority"] == "indistinguishable"
    assert len(out["rows"]) == 9


def test_bootstrap_cache_matches_score_track():
    """The bootstrap point estimate must equal the headline pycocotools mAP, for closed and open labels."""
    pytest.importorskip("pycocotools")
    from experiments.scripts import detection_runner as dr
    cats = [dict(id=1, name="Table"), dict(id=2, name="Chart-Graph")]
    images = [dict(id=i, width=100, height=100, file_name=f"{i}.jpg") for i in (1, 2, 3)]
    anns = [dict(id=1, image_id=1, category_id=1, bbox=[10, 10, 40, 40], area=1600, iscrowd=0),
            dict(id=2, image_id=2, category_id=2, bbox=[50, 50, 30, 30], area=900, iscrowd=0),
            dict(id=3, image_id=3, category_id=1, bbox=[5, 5, 20, 20], area=400, iscrowd=0)]
    gt = dict(images=images, annotations=anns, categories=cats)
    tax = {"Table": ["table"], "Chart-Graph": ["chart"]}
    for vocab, lab in (("closed", {"Table": "Table", "Chart-Graph": "Chart-Graph"}), ("open", {"Table": "a table", "Chart-Graph": "chart"})):
        rows = [dict(image_id=1, ok=True, dets=[dict(label=lab["Table"], bbox=[12, 12, 38, 38], score=.9),
                                                dict(label=lab["Chart-Graph"], bbox=[0, 0, 10, 10], score=.4)]),
                dict(image_id=2, ok=True, dets=[dict(label=lab["Chart-Graph"], bbox=[52, 50, 30, 28], score=.8)]),
                dict(image_id=3, ok=False, reason="oom", dets=[])]
        headline = dr.score_track(gt, rows, vocab, tax, image_ids=[1, 2, 3])["scored"]["ap_50_95"]
        cache = te.detection_cache(gt, rows, vocab, tax, [1, 2, 3])
        assert cache.metrics()["map_50_95"] == pytest.approx(headline, abs=1e-9)


def test_seed_summary():
    ckpts = [dict(id=f"{m}_s{s}", model=m) for m in te.MODEL_ADAPTER for s in (0, 1, 2)]
    scores = {c["id"]: dict(scored=dict(ap_50_95=0.5 + 0.01 * i, ap50=0.6, ap_medium=0.3, ap_large=0.7))
              for i, c in enumerate(ckpts)}
    rows = {r["model"]: r for r in te.seed_summary(scores, ckpts)}
    assert rows["yolo11n_ft"]["ap_50_95_mean"] == pytest.approx(0.51)
    assert rows["yolo11n_ft"]["ap_50_95_sd"] == pytest.approx(0.01)
