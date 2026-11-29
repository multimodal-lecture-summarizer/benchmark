"""Shared summary delivery: behaviour, and byte-identity with the application copy pinned by the protocol."""
import hashlib
import json
from pathlib import Path

import pytest

from experiments.scripts import summary_delivery as sd

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "experiments/scripts/summary_delivery.py"
APP_COPY = ROOT.parent / "multimodal-lecture-summarizer/ai_workers/modules/summarization/summary_delivery.py"
PROTOCOL = ROOT / "experiments/registry/protocols/tib-summ-v2/protocol.json"


def normalized_sha256(path):
    """Line-ending independent hash, so a CRLF checkout does not break the pin."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def test_keeps_whole_sentences_within_cap():
    out = sd.deliver("One two three. Four five six seven. Eight nine.", 7)
    assert out["text"] == "One two three. Four five six seven."
    assert out["raw_words"] == 9 and out["delivered_words"] == 7
    assert not out["flags"]["truncated_tail"] and not out["flags"]["forced_cut"]


def test_drops_unterminated_tail_and_flags_it():
    out = sd.deliver("One two three. Four five six seven eight", 20)
    assert out["text"] == "One two three."
    assert out["flags"]["truncated_tail"] is True


def test_single_unterminated_segment_is_kept_but_flagged():
    out = sd.deliver("only a fragment", 20)
    assert out["text"] == "only a fragment" and out["flags"]["truncated_tail"] is True


def test_oversized_first_sentence_is_cut_at_a_word_boundary():
    out = sd.deliver("a b c d e f g h.", 3)
    assert out["text"] == "a b c" and out["flags"]["forced_cut"] is True


def test_line_breaks_split_segments_and_closing_quotes_terminate():
    out = sd.deliver('He said "stop."\nNext line here.\nunfinished tail', 50)
    assert out["text"] == 'He said "stop." Next line here.'
    assert out["flags"]["truncated_tail"] is True


def test_no_text_is_ever_added():
    raw = "Alpha beta. Gamma delta epsilon."
    assert set(sd.deliver(raw, 3)["text"].split()) <= set(raw.split())


def test_underfill_and_repetition_flags():
    short = sd.deliver("Tiny summary.", 240)
    assert short["flags"]["underfill"] is True
    looped = sd.deliver("We use the model. We use the model. We use the model.", 240)
    assert looped["flags"]["repetition"] is True
    full = sd.deliver(" ".join(f"w{i}" for i in range(200)) + ".", 240)
    assert full["flags"]["underfill"] is False and full["flags"]["repetition"] is False


@pytest.mark.parametrize("raw, cap", [("", 10), ("   \n ", 10), ("ok.", 0), ("ok.", 2.5)])
def test_rejects_empty_output_and_bad_cap(raw, cap):
    with pytest.raises(ValueError):
        sd.deliver(raw, cap)


def test_module_hash_is_pinned_in_protocol():
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    assert protocol["delivery"]["sha256"] == normalized_sha256(MODULE)


@pytest.mark.skipif(not APP_COPY.exists(), reason="application repository not checked out beside benchmark")
def test_application_copy_is_identical():
    assert normalized_sha256(APP_COPY) == normalized_sha256(MODULE)
