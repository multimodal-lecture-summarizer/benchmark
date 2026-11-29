import os
from pathlib import Path

import pytest
from PIL import Image

from experiments.scripts import lvvo_finetune_data as fd
from experiments.scripts import rtdetr_hf_finetune as rf

CATS = [dict(id=1, name="Table"), dict(id=2, name="Chart-Graph"),
        dict(id=3, name="Photographic-image"), dict(id=4, name="Visual-illustration")]
HF_CACHE = Path.home() / ".cache/huggingface/hub/models--PekingU--rtdetr_r18vd"


def test_zoom_out_moves_boxes_with_the_image():
    image = Image.new("RGB", (200, 100), (255, 0, 0))
    canvas, anns = rf.zoom_out(image, [dict(bbox=[20.0, 10.0, 100.0, 50.0], category_id=0)], 0.5, (40, 20))
    assert canvas.size == (200, 100)
    assert anns[0]["bbox"] == [50.0, 25.0, 50.0, 25.0]
    assert anns[0]["area"] == pytest.approx(1250.0)
    assert canvas.getpixel((60, 30)) == (255, 0, 0) and canvas.getpixel((5, 5)) == rf.PAD_RGB


def _fixture(tmp_path):
    images, anns = [], []
    for i in (1, 2):
        Image.new("RGB", (320, 180), (200, 200, 200)).save(tmp_path / f"img{i}.jpg")
        images.append(dict(id=i, file_name=f"img{i}.jpg", width=320, height=180))
        anns.append(dict(id=i, image_id=i, category_id=i, bbox=[30, 20, 120, 80], area=9600, iscrowd=0))
    gt = dict(images=images, annotations=anns, categories=CATS)
    split = dict(image_roles={"1": "train", "2": "train"})
    return gt, fd.role_items(gt, split, "train", tmp_path)


@pytest.mark.skipif(not HF_CACHE.exists(), reason="PekingU/rtdetr_r18vd not in the local HF cache")
def test_one_training_step_and_val_scoring_on_cpu(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("pycocotools")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    gt, items = _fixture(tmp_path)
    model, processor = rf.build_model(gt, rf.RTDETR_TRAIN["repo"])
    assert model.config.id2label == {0: "Table", 1: "Chart-Graph", 2: "Photographic-image", 3: "Visual-illustration"}

    groups = rf.param_groups(model, 1e-4, 1e-5, 1e-4)
    assert [g["lr"] for g in groups] == [1e-5, 1e-4] and all(g["params"] for g in groups)

    cat_index = {c["id"]: i for i, c in enumerate(CATS)}
    ds = rf.LvvoDetectionDataset(items, cat_index, True, {**rf.RTDETR_TRAIN, "zoom_out_prob": 1.0})
    batch = rf.make_collate(processor)([ds[0], ds[1]])
    assert batch["labels"][0]["class_labels"].tolist() == [0]
    loss = model(pixel_values=batch["pixel_values"], labels=batch["labels"]).loss
    assert torch.isfinite(loss)
    loss.backward()

    with torch.no_grad():
        stats = rf.val_score(model, processor, items, gt, "cpu")
    assert set(stats) >= {"ap_50_95", "ap50"} and -1.0 <= stats["ap_50_95"] <= 1.0


def _tiny_random_model(gt, repo):
    """Small randomly initialised RT-DETR built from a local config: exercises the training loop
    without downloading pretrained weights."""
    from transformers import RTDetrConfig, RTDetrForObjectDetection, RTDetrImageProcessor
    names = fd.class_names(gt)
    config = RTDetrConfig(num_labels=len(names), id2label=dict(enumerate(names)), num_queries=20,
                          decoder_layers=1, encoder_layers=1, num_denoising=0)
    processor = RTDetrImageProcessor(size={"height": 160, "width": 160})
    return RTDetrForObjectDetection(config), processor


def test_pause_then_resume_loads_state_on_cpu(tmp_path, monkeypatch):
    """Pause after one epoch, then resume to completion; state.pt is always loaded on CPU.

    Loading it onto the training device made torch.set_rng_state fail on the first CUDA resume.
    That failure needs a GPU to reproduce; here the CPU run checks the resume path end to end and
    that the loader asks for CPU and gets a CPU uint8 RNG state back."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("pycocotools")
    monkeypatch.setattr(rf, "build_model", _tiny_random_model)
    gt, items = _fixture(tmp_path)
    small = dict(max_epochs=2, batch=2, num_workers=0)

    first = rf.train_seed(gt, items, items, tmp_path / "out", 0, device="cpu", deadline=0, **small)
    assert first["status"] == "paused" and first["epochs_run"] == 1

    real_load, seen = torch.load, []
    def recording_load(*args, **kwargs):
        seen.append(kwargs.get("map_location"))
        state = real_load(*args, **kwargs)
        assert state["torch_rng"].device.type == "cpu" and state["torch_rng"].dtype == torch.uint8
        return state
    monkeypatch.setattr(torch, "load", recording_load)

    done = rf.train_seed(gt, items, items, tmp_path / "out", 0, device="cpu", **small)
    assert seen == ["cpu"]
    assert done["status"] == "done" and done["epochs_run"] == 2
