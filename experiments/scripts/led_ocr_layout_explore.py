"""Exploratory three-arm LED OCR run: A (transcript), D (flat slide OCR), L (OCR grouped by slide element).

`generate` makes three LED summaries per video from one extracted input (inputs come from
led_ocr_ablation_extract.py run with the slide-element detector on). Only LED_INCLUDE_OCR and LED_OCR_LAYOUT
differ between arms. A failed cell is final. Summary and source texts go to a private file; the receipt carries
hashes and counts only. Scoring reuses led_ocr_ablation_score.py unchanged.

`analyze` reads the text-free receipts and reports L minus D (primary), L minus A and D minus A with the v1
thresholds. Nothing was frozen before the outputs, so the label is exploratory, not confirmatory.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from experiments.scripts.led_ocr_ablation_extract import (
    EXTRACTION_ENV, append_ledger, assert_app_commit, assert_pinned_settings, assert_private_dir, gpu_line, log,
    log_traceback, read_ledger, read_rows, video_slug,
)
from experiments.scripts.led_ocr_ablation_generate import cell_key, plain_transcript, sha256_text, valid_cell

PROTOCOL_ID = "led-ocr-layout-explore-261208"
ARMS = ("A", "D", "L")
# arm -> (LED_INCLUDE_OCR, LED_OCR_LAYOUT)
ARM_SETTINGS = {"A": (False, False), "D": (True, False), "L": (True, True)}
CONTRASTS = {"L_minus_D": ("D", "L"), "L_minus_A": ("A", "L"), "D_minus_A": ("A", "D")}
PRIMARY_CONTRAST = "L_minus_D"
PRIMARY, GUARD = "rougeL_f1_at_350", "minicheck_evidence_full"
# v1 decision values, reused for an exploratory label (not frozen for this run).
RULES = {"min_comparable_pairs": 32, "primary": {"margin": 0.01}, "guard": {"margin": 0.03},
         "interval": {"level": 0.95, "resamples": 10000, "seed": 20261208}}
LABELS = {"ocr_helps_summary": "layout_helps_summary", "ocr_hurts_summary": "layout_hurts_summary",
          "no_difference": "no_difference", "no_selection": "no_selection"}


def arm_source(arm: str, utterances: list[dict], keyframes: list[dict], merge) -> tuple[str, dict]:
    """The LED input the app builds for this arm, plus the merge stats (zeros for arm A)."""
    if arm == "A":
        transcript = plain_transcript(utterances)
        return transcript, {"transcript_words": len(transcript.split()), "ocr_words": 0, "slides_used": 0, "element_units": 0}
    return merge(utterances, keyframes, layout=ARM_SETTINGS[arm][1])


def generate_cell(video: dict, arm: str, inputs: dict, led, set_flags, merge, call_counter: list,
                  observed: dict | None = None) -> tuple[dict, dict]:
    """One cell. `led` is build_led_result, `set_flags(include_ocr, layout)` sets the two app settings, `merge` is
    merge_speech_and_ocr. `observed["match"]` is set by a wrapper around led_map_reduce: whether the token ids LED
    received equal the encoding of the source expected for the arm. Returns (receipt row, private row)."""
    data = inputs["data"]
    utterances, keyframes, chapters = data["utterances"], data["keyframes"], data["chapters"]
    observed = observed if observed is not None else {}
    row = {"id": video["id"], "stratum": video["stratum"], "arm": arm, "input_sha256": inputs["_sha256"]}
    private = {"id": video["id"], "arm": arm}
    started = time.perf_counter()
    try:
        transcript = plain_transcript(utterances)
        source, stats = arm_source(arm, utterances, keyframes, merge)
        observed["expected_source"], observed["match"] = source, None
        row.update(source_sha256=sha256_text(source), transcript_words=stats["transcript_words"],
                   ocr_words=stats["ocr_words"], slides_used=stats["slides_used"], element_units=stats.get("element_units", 0))
        if arm == "L":
            row["layout_changed_input"] = source != merge(utterances, keyframes, layout=False)[0]
        private.update(source_text=source, transcript_text=transcript)
        set_flags(*ARM_SETTINGS[arm])
        call_counter[0] = 0
        result = led(utterances, keyframes, chapters, f"ocrlay-{video_slug(video['id'])}-{arm}", "en", "detailed")
        reason = valid_cell(arm, result)
        if reason:
            raise ValueError(reason)
        row["source_observed_match"] = observed.get("match")
        if observed.get("match") is False:
            raise ValueError("source_mismatch: LED input differs from the expected source")
        if arm != "A" and (row["ocr_words"] > 0) != ("OCR" in str(result.get("model_used"))):
            raise ValueError("ocr_flag_inconsistent: harness and app disagree on OCR use")
        summary = result["summary"]
        row.update(status="ok", model_used=result["model_used"], word_count=len(summary.split()),
                   summary_sha256=sha256_text(summary), led_calls=call_counter[0])
        private["summary_text"] = summary
    except Exception as error:  # noqa: BLE001 - recorded, never rerun
        log_traceback(Path(os.environ.get("ABLATION_LOG_DIR", ".")), f"{video['id']}|{arm}")
        row.update(status="error", error=type(error).__name__, detail=str(error)[:160])
    row["generation_seconds"] = round(time.perf_counter() - started, 1)
    return row, private


def source_check(rows: list[dict]) -> list[str]:
    """Audit problems: all three arms present and reading one input; L equals D exactly when layout changed nothing."""
    problems = []
    by_video: dict[str, dict] = {}
    for row in rows:
        by_video.setdefault(row["id"], {})[row["arm"]] = row
    for vid, arms in by_video.items():
        if set(arms) != set(ARMS):
            problems.append(f"{vid}: missing arm {sorted(set(ARMS) - set(arms))}")
            continue
        if len({arms[a]["input_sha256"] for a in ARMS}) != 1:
            problems.append(f"{vid}: arms read different inputs")
        same = arms["L"]["source_sha256"] == arms["D"]["source_sha256"]
        if same == arms["L"].get("layout_changed_input", not same):
            problems.append(f"{vid}: layout_changed_input disagrees with the source hashes")
    return problems


def generate_main(args) -> int:
    out_dir, protocol_dir, app_root = Path(args.out_dir).resolve(), Path(args.protocol_dir).resolve(), Path(args.app_root).resolve()
    cohort = json.loads((protocol_dir / "cohort.json").read_text(encoding="utf-8"))
    videos = cohort["smoke_videos" if args.set == "smoke" else "videos"]
    extracted = read_ledger(out_dir / f"extract_ledger_{args.set}.jsonl")
    receipt_path = out_dir / f"cells_receipt_{args.set}.jsonl"
    private_path = out_dir / f"cells_private_{args.set}.jsonl"
    done = {cell_key(r["id"], r["arm"]) for r in read_rows(receipt_path)}

    assert_app_commit(app_root, protocol_dir)
    assert_private_dir(out_dir)
    os.chdir(app_root)
    sys.path.insert(0, str(app_root))
    os.environ.update(EXTRACTION_ENV)
    from ai_workers.core.config import worker_settings
    from ai_workers.modules.summarization import led_summarizer
    from ai_workers.modules.summarization.led_summarizer import build_led_result
    from ai_workers.modules.summarization.ocr_evidence import merge_speech_and_ocr

    assert_pinned_settings(worker_settings)
    if not hasattr(worker_settings, "LED_OCR_LAYOUT"):
        raise SystemExit("app checkout has no LED_OCR_LAYOUT; pin an app commit that includes the layout input")
    import torch

    if not torch.cuda.is_available():  # infrastructure failure, not a result: stop before any cell is written
        raise SystemExit("no CUDA GPU; no cell written")
    from ai_workers.core.torch_load_patch import patch_transformers_torch_load_check

    patch_transformers_torch_load_check()
    led_summarizer.load_led()  # fails here, not as 120 permanent error cells

    calls = [0]
    original_generate = led_summarizer.LedModel.generate

    def counted(self, ids, max_new_tokens, *rest, **kwargs):
        calls[0] += 1
        return original_generate(self, ids, max_new_tokens, *rest, **kwargs)

    led_summarizer.LedModel.generate = counted
    observed: dict = {}
    original_map_reduce = led_summarizer.led_map_reduce

    def watched(source_ids, encode, generate):
        observed["match"] = list(source_ids) == list(encode(observed["expected_source"]))
        return original_map_reduce(source_ids, encode, generate)

    led_summarizer.led_map_reduce = watched
    (out_dir / f"generate_env_{args.set}.json").write_text(json.dumps(
        {k: getattr(worker_settings, k) for k in ("LED_MODEL", "LED_MODEL_REVISION", "SUMMARIZER_ENGLISH_BACKEND",
                                                   "LED_KEEP_RESIDENT", "LED_MIN_NEW_TOKENS")}, indent=2), encoding="utf-8")

    def set_flags(include_ocr: bool, layout: bool) -> None:
        worker_settings.LED_INCLUDE_OCR = include_ocr
        worker_settings.LED_OCR_LAYOUT = layout

    os.environ["ABLATION_LOG_DIR"] = str(out_dir / "logs")
    log(f"set={args.set}: {len(videos)} videos, {len(done)} cells already in the receipt; model={worker_settings.LED_MODEL}")
    log(f"GPU: {gpu_line()}")
    for index, video in enumerate(videos, 1):
        info = extracted.get(video["id"])
        if not info or info.get("status") != "ok":
            for arm in ARMS:  # not comparable; recorded, not skipped silently
                if cell_key(video["id"], arm) not in done:
                    append_ledger(receipt_path, {"id": video["id"], "stratum": video["stratum"], "arm": arm,
                                                 "status": "error", "error": "missing_input"})
            continue
        inputs = json.loads(Path(info["input_path"]).read_text(encoding="utf-8"))
        inputs["_sha256"] = info["input_sha256"]
        for arm in ARMS:
            if cell_key(video["id"], arm) in done:
                continue
            log(f"[{index}/{len(videos)}] {video['id']} arm {arm}: generating (LED_INCLUDE_OCR, LED_OCR_LAYOUT = {ARM_SETTINGS[arm]})")
            row, private = generate_cell(video, arm, inputs, build_led_result, set_flags, merge_speech_and_ocr, calls, observed)
            with private_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(private, ensure_ascii=False) + "\n")
            append_ledger(receipt_path, row)
            if row["status"] == "ok":
                log(f"[{index}/{len(videos)}] {video['id']} arm {arm}: OK in {row['generation_seconds']}s | words={row['word_count']} "
                    f"led_calls={row['led_calls']} | ocr_words={row['ocr_words']} slides={row['slides_used']} "
                    f"element_units={row['element_units']} layout_changed={row.get('layout_changed_input', '-')} "
                    f"| source_match={row['source_observed_match']} model={row['model_used']}")
            else:
                log(f"[{index}/{len(videos)}] {video['id']} arm {arm}: ERROR {row['error']}: {row.get('detail')}")
    final = read_rows(receipt_path)
    log(f"finished: {sum(r.get('status') == 'ok' for r in final)} ok cells, {sum(r.get('status') == 'error' for r in final)} error cells; GPU: {gpu_line()}")
    return 0


def contrast_pairs(cohort_ids: dict[str, str], scores: list[dict], base: str, test: str) -> list[dict]:
    """One entry per cohort video: test minus base on the primary and guard metrics, or a reason it is not comparable."""
    from experiments.scripts.led_ocr_ablation_analysis import metric_value

    by_cell = {(r["id"], r["arm"]): r for r in scores}
    pairs = []
    for vid in sorted(cohort_ids):
        pair = {"id": vid, "stratum": cohort_ids[vid], "comparable": False}
        x, y = by_cell.get((vid, base)), by_cell.get((vid, test))
        if not x or not y:
            pair["reason"] = "not scored: " + ",".join(a for a, r in ((base, x), (test, y)) if not r)
        else:
            values = {m: (metric_value(x, m), metric_value(y, m)) for m in (PRIMARY, GUARD)}
            missing = [m for m, (a, b) in values.items() if a is None or b is None]
            if missing:
                pair["reason"] = "metric missing: " + ",".join(missing)
            else:
                pair.update(comparable=True, delta={m: b - a for m, (a, b) in values.items()})
        pairs.append(pair)
    return pairs


def summarize_contrast(pairs: list[dict]) -> dict:
    from experiments.scripts.led_ocr_ablation_analysis import contrast, decide

    comparable = sum(p["comparable"] for p in pairs)
    primary, guard = contrast(pairs, PRIMARY, RULES), contrast(pairs, GUARD, RULES)
    verdict = decide(primary, guard, comparable, RULES) if comparable else {"label": "no_selection", "reason": "no comparable pair"}
    deltas = [p["delta"][PRIMARY] for p in pairs if p["comparable"]]
    return {"comparable_pairs": comparable, "primary": {"metric": PRIMARY, **primary}, "guard": {"metric": GUARD, **guard},
            "label": LABELS[verdict["label"]], "reason": verdict["reason"],
            "test_better": sum(d > 0 for d in deltas), "test_worse": sum(d < 0 for d in deltas), "ties": sum(d == 0 for d in deltas)}


def analyze(cohort: dict, scores: list[dict], cells: list[dict], extract: list[dict]) -> dict:
    """Exploratory analysis from the text-free receipts. The cohort is the denominator for every contrast."""
    from experiments.scripts.led_ocr_ablation_analysis import mean_or_none, metric_value

    ids = {v["id"]: v["stratum"] for v in cohort["videos"]}
    out = {"protocol_id": PROTOCOL_ID, "label_kind": "exploratory_post_hoc", "cohort_size": len(ids),
           "primary_contrast": PRIMARY_CONTRAST, "contrasts": {}}
    for name, (base, test) in CONTRASTS.items():
        out["contrasts"][name] = summarize_contrast(contrast_pairs(ids, scores, base, test))
    changed = {c["id"] for c in cells if c["arm"] == "L" and c.get("status") == "ok" and c.get("layout_changed_input")}
    subset = contrast_pairs({k: v for k, v in ids.items() if k in changed}, scores, "D", "L")
    out["layout_changed_subset"] = {"videos": len(changed), **summarize_contrast(subset)}
    out["layout_changed_subset"]["note"] = "descriptive: videos where L's input differs from D's; label thresholds not meaningful at this size"
    out["by_arm"] = {}
    for arm in ARMS:
        mine = [r for r in scores if r["arm"] == arm]
        ok = [c for c in cells if c["arm"] == arm and c.get("status") == "ok"]
        out["by_arm"][arm] = {
            "scored": len(mine), "ok_cells": len(ok),
            PRIMARY: mean_or_none([metric_value(r, PRIMARY) for r in mine]),
            "rougeL_f1_at_120": mean_or_none([metric_value(r, "rougeL_f1_at_120") for r in mine]),
            "bertscore_f1": mean_or_none([metric_value(r, "bertscore_f1") for r in mine]),
            GUARD: mean_or_none([metric_value(r, GUARD) for r in mine]),
            "minicheck_transcript_only": mean_or_none([metric_value(r, "minicheck_evidence_transcript") for r in mine]),
            "slide_term_coverage": mean_or_none([r.get("slide_term_coverage") for r in mine]),
            "word_count": mean_or_none([r.get("word_count") for r in mine]),
            "ocr_words": mean_or_none([c.get("ocr_words") for c in ok]),
            "element_units": mean_or_none([c.get("element_units") for c in ok]),
        }
    ok_extract = [r for r in extract if r.get("status") == "ok"]
    out["extraction"] = {
        "ok_videos": len(ok_extract), "error_videos": sorted(r["id"] for r in extract if r.get("status") == "error"),
        "detector_never_ran": sorted(r["id"] for r in ok_extract if not r.get("slide_element_stage_ran")),
        "no_ocr_blocks": sorted(r["id"] for r in ok_extract if not r.get("keyframes_with_ocr_blocks")),
        "slide_elements_with_text": sum(r.get("slide_elements_with_text") or 0 for r in ok_extract),
    }
    return out


def analyze_main(args) -> int:
    out_dir = Path(args.out_dir)
    cohort = json.loads((Path(args.protocol_dir) / "cohort.json").read_text(encoding="utf-8"))
    if args.set == "smoke":
        cohort = {"videos": cohort["smoke_videos"]}
    result = analyze(cohort, read_rows(out_dir / f"scores_receipt_{args.set}.jsonl"),
                     read_rows(out_dir / f"cells_receipt_{args.set}.jsonl"), read_rows(out_dir / f"extract_ledger_{args.set}.jsonl"))
    target = out_dir / f"analysis_explore_{args.set}.json"
    target.write_text(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({name: {k: c[k] for k in ("label", "comparable_pairs", "test_better", "test_worse", "ties")}
                      | {"mean": c["primary"]["mean"], "ci": [c["primary"]["low"], c["primary"]["high"]]}
                      for name, c in result["contrasts"].items()}, indent=2))
    print(f"full result: {target}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate", help="three LED summaries per extracted video (GPU, app venv)")
    gen.add_argument("--app-root", required=True)
    ana = sub.add_parser("analyze", help="exploratory contrasts from the text-free receipts (no GPU)")
    for p in (gen, ana):
        p.add_argument("--out-dir", required=True, help="private run folder from the extract step")
        p.add_argument("--set", choices=("smoke", "cohort"), required=True)
        p.add_argument("--protocol-dir", required=True)
    args = parser.parse_args(argv)
    return generate_main(args) if args.command == "generate" else analyze_main(args)


if __name__ == "__main__":
    raise SystemExit(main())
