import pytest

from experiments.scripts import led_ocr_layout_explore as ex
from experiments.scripts.led_ocr_ablation_extract import layout_counts

VIDEO = {"id": "10.5446/1", "stratum": "S1_cs_talk_scored"}
INPUTS = {"_sha256": "h", "data": {"utterances": [{"text": " one two "}, {"text": "three"}], "keyframes": [], "chapters": []}}
FLAT = "one Slide: Results. epoch. loss. two three"
LAYOUT = "one Slide: Results. Table: epoch; loss. two three"


@pytest.fixture(autouse=True)
def _private_log_dir(tmp_path, monkeypatch):
    """Failed cells write tracebacks to ABLATION_LOG_DIR; keep them out of the checkout."""
    monkeypatch.setenv("ABLATION_LOG_DIR", str(tmp_path))


def merge(utterances, keyframes, layout=False):
    return (LAYOUT if layout else FLAT), {"transcript_words": 3, "ocr_words": 4, "slides_used": 1, "element_units": int(layout)}


def merge_no_elements(utterances, keyframes, layout=False):
    return FLAT, {"transcript_words": 3, "ocr_words": 4, "slides_used": 1, "element_units": 0}


def led_for(model="LED (x, map-reduce + OCR)", method="led"):
    def led(*args):
        return {"summary_method": method, "model_used": model, "summary": "A short summary."} if method else None
    return led


def run(arm, led=None, merge_fn=merge):
    flags = []
    row, private = ex.generate_cell(VIDEO, arm, INPUTS, led or led_for(), lambda *f: flags.append(f), merge_fn, [1], {})
    return row, private, flags


def test_each_arm_sets_both_flags_and_its_source():
    a, pa, fa = run("A", led_for("LED (x, map-reduce)"))
    d, pd_, fd = run("D")
    l, pl, fl = run("L")
    assert (fa, fd, fl) == ([(False, False)], [(True, False)], [(True, True)])
    assert pa["source_text"] == "one two three" and a["ocr_words"] == 0
    assert pd_["source_text"] == FLAT and pl["source_text"] == LAYOUT
    assert l["element_units"] == 1 and l["layout_changed_input"] is True
    assert all(r["status"] == "ok" for r in (a, d, l))


def test_layout_without_elements_matches_flat_and_says_so():
    l, private, _ = run("L", merge_fn=merge_no_elements)
    assert private["source_text"] == FLAT and l["layout_changed_input"] is False


def test_arm_a_with_ocr_in_model_is_an_error():
    row, _, _ = run("A", led_for("LED (x, map-reduce + OCR)"))
    assert row["status"] == "error" and "arm_a_contains_ocr" in row["detail"]


def test_ocr_flag_inconsistency_is_an_error():
    row, _, _ = run("L", led_for("LED (x, map-reduce)"))
    assert row["status"] == "error" and row["error"] == "ValueError"


def test_source_check_flags_missing_arm_and_mismatch():
    def cell(arm, source, changed=None, sha="h"):
        row = {"id": "v", "arm": arm, "input_sha256": sha, "source_sha256": source}
        if changed is not None:
            row["layout_changed_input"] = changed
        return row

    clean = [cell("A", "t"), cell("D", "f"), cell("L", "g", True)]
    assert ex.source_check(clean) == []
    assert ex.source_check([cell("A", "t"), cell("D", "f")]) == ["v: missing arm ['L']"]
    assert "layout_changed_input disagrees" in ex.source_check([cell("A", "t"), cell("D", "f"), cell("L", "f", True)])[0]
    assert "different inputs" in ex.source_check([cell("A", "t"), cell("D", "f", sha="x"), cell("L", "g", True)])[0]


def _score(vid, arm, rouge, guard=0.7):
    return {"id": vid, "stratum": "S1", "arm": arm, "rougeL_f1_at_350": rouge, "minicheck_evidence_full": {"mean_prob": guard},
            "word_count": 60}


def test_analyze_reports_three_contrasts_and_changed_subset():
    videos = [{"id": f"v{i}", "stratum": "S1"} for i in range(40)]
    scores, cells = [], []
    for i, v in enumerate(videos):
        changed = i < 10
        for arm, rouge in (("A", 0.20), ("D", 0.21), ("L", 0.25 if changed else 0.21)):
            scores.append(_score(v["id"], arm, rouge))
            cells.append({"id": v["id"], "arm": arm, "status": "ok", "layout_changed_input": changed if arm == "L" else None})
    result = ex.analyze({"videos": videos}, scores, cells, [{"id": "v0", "status": "ok", "slide_element_stage_ran": 3,
                                                               "keyframes_with_ocr_blocks": 3, "slide_elements_with_text": 2}])
    ld = result["contrasts"]["L_minus_D"]
    assert result["label_kind"] == "exploratory_post_hoc" and result["primary_contrast"] == "L_minus_D"
    assert ld["comparable_pairs"] == 40 and abs(ld["primary"]["mean"] - 0.01) < 1e-9
    assert (ld["test_better"], ld["ties"]) == (10, 30)
    assert result["contrasts"]["D_minus_A"]["test_better"] == 40
    assert result["layout_changed_subset"]["videos"] == 10
    assert abs(result["layout_changed_subset"]["primary"]["mean"] - 0.04) < 1e-9
    assert result["extraction"]["detector_never_ran"] == [] and result["extraction"]["slide_elements_with_text"] == 2


def test_too_few_pairs_is_no_selection():
    videos = [{"id": f"v{i}", "stratum": "S1"} for i in range(40)]
    scores = [_score(f"v{i}", arm, 0.2) for i in range(5) for arm in ex.ARMS]
    result = ex.analyze({"videos": videos}, scores, [], [])
    assert result["contrasts"]["L_minus_D"]["label"] == "no_selection"


def test_layout_counts_tell_whether_the_detector_ran():
    keyframes = [
        {"ocr_blocks": [{"line_index": 0, "text": "x"}],
         "detected_objects": {"slide_elements": [{"label": "table", "text": "a | b"}, {"label": "photo", "text": ""}]}},
        {"ocr_blocks": [], "detected_objects": {"slide_elements": []}},
        {"detected_objects": {"keyframe_bboxes": []}},
        {"detected_objects": None},
    ]
    assert layout_counts(keyframes) == {"keyframes_with_ocr_blocks": 1, "slide_element_stage_ran": 2,
                                        "slide_elements": 2, "slide_elements_with_text": 1}
