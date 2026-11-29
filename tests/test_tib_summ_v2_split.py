"""tib-summ-v2 split on a synthetic ledger: exclusions, group rule, quotas, determinism. No TIB text is read."""
from collections import Counter

import pytest

from experiments.scripts import tib_summ_v2_split as sp

CUTS = [3447, 5891]
WORDS = {"short": 2000, "medium": 4500, "long": 8000}


def ledger(n_per_stratum=300, share=(1, 1, 1)):
    rows = []
    for s, k in zip(sp.STRATA, share):
        for i in range(n_per_stratum * k):
            rid = f"train:{s[0]}{i}"
            rows.append({"record_id": rid, "split": "train", "role_eligible": True, "allowed": True,
                         "group_id": f"g-{rid}", "source_words": WORDS[s]})
    rows.append({"record_id": "valid:1", "split": "valid", "role_eligible": True, "allowed": True,
                 "group_id": "g-valid:1", "source_words": 4000})
    return rows


def split(rows, excluded=(), test_n=60, dev_n=30, seed=1):
    return sp.build_split(rows, set(excluded), CUTS, test_n, dev_n, seed)


def test_sizes_quotas_and_disjointness():
    out = split(ledger())
    assert len(out["test_ids"]) == 60 and len(out["dev_ids"]) == 30
    assert not set(out["test_ids"]) & set(out["dev_ids"])
    assert out["test_quotas"] == {"short": 20, "medium": 20, "long": 20}
    assert Counter(out["strata"][i] for i in out["test_ids"]) == Counter(out["test_quotas"])


def test_only_train_records_are_used():
    out = split(ledger())
    assert all(i.startswith("train:") for i in out["test_ids"] + out["dev_ids"])


def test_exclusions_are_applied_and_counted():
    rows = ledger()
    rows[0]["role_eligible"] = False
    rows[1]["allowed"] = False
    rows[2]["group_id"] = rows[3]["group_id"]  # two records share a source group
    inspected = {rows[4]["record_id"]}
    out = split(rows, excluded=inspected | {rows[2]["record_id"]})  # rows[2]: grouped AND exposed
    chosen = set(out["test_ids"]) | set(out["dev_ids"])
    assert not chosen & {r["record_id"] for r in rows[:5]}
    # Every applying reason is counted; the distinct total is separate.
    assert out["excluded_counts"] == {"multi_record_group": 2, "not_role_eligible": 1,
                                      "previously_exposed": 2, "rights_not_allowed": 1}
    assert out["excluded_total"] == 5


def test_train_record_grouped_with_a_valid_record_is_excluded():
    rows = ledger()
    rows[0]["group_id"] = "g-valid:1"
    out = split(rows)
    assert rows[0]["record_id"] not in set(out["test_ids"]) | set(out["dev_ids"])
    assert out["excluded_counts"] == {"multi_record_group": 1}


def test_quotas_follow_pool_proportions():
    out = split(ledger(n_per_stratum=100, share=(1, 2, 3)), test_n=60, dev_n=30)
    assert out["test_quotas"] == {"short": 10, "medium": 20, "long": 30}
    assert sp.quotas({"short": 1, "medium": 1, "long": 1}, 400) == {"short": 134, "medium": 133, "long": 133}


def test_same_seed_same_split_other_seed_differs():
    rows = ledger()
    assert split(rows, seed=3) == split(rows, seed=3)
    assert split(rows, seed=3)["test_ids"] != split(rows, seed=4)["test_ids"]


def test_input_order_does_not_change_the_split():
    rows = ledger()
    assert split(rows) == split(list(reversed(rows)))


def test_short_stratum_raises():
    with pytest.raises(ValueError, match="stratum"):
        split(ledger(n_per_stratum=20), test_n=60, dev_n=30)


def test_ids_hash_ignores_order():
    assert sp.ids_sha256(["b", "a"]) == sp.ids_sha256(["a", "b"]) != sp.ids_sha256(["a"])


def test_train_id_scan_matches_every_identifier_form(tmp_path):
    f = tmp_path / "x.txt"
    f.write_text('{"record_id": "train:12"} train/7 "ID: (\'train\', 31) | DOI" valid:3 xtrain:9 '
                 'train  44  10.5446/18349  and https://doi.org/10.5446/99999', encoding="utf-8")
    by_doi = {"18349": "train:0"}  # 99999 belongs to no train record
    assert sp.mentioned_train_ids([f], by_doi) == {"train:12", "train:7", "train:31", "train:0"}


def test_notebook_counts_sources_and_text_showing_outputs_only(tmp_path):
    import json as _json
    def out(text):
        return {"output_type": "stream", "text": [text]}
    nb = {"cells": [
        {"source": ["review = [('train', 5)]"], "outputs": [out("train:1 train:2 [reused_abstract]")]},  # metadata
        {"source": [""], "outputs": [out("ID: ('train', 3) | DOI\nABSTRACT (full):\nsome text")]},
        {"source": [""], "outputs": [{"output_type": "display_data",
                                      "data": {"text/plain": ["split source_index doi abstract_preview\n"
                                                              "train 4 10.5446/444 (DOI) In this talk ..."]}}]},
    ]}
    f = tmp_path / "eda.ipynb"
    f.write_text(_json.dumps(nb), encoding="utf-8")
    # pandas rows carry the DOI, mapped through the ledger; the metadata-only output adds nothing
    assert sp.mentioned_train_ids([f], {"444": "train:4"}) == {"train:5", "train:3", "train:4"}


def test_doi_key_normalises_ledger_and_url_forms():
    assert sp.doi_key("10.5446/18349 (DOI)") == "18349"
    assert sp.doi_key("https://doi.org/10.5446/18349") == "18349"
    assert sp.doi_key(None) is None and sp.doi_key("n/a") is None


def test_exposure_files_skip_non_tib_and_own_protocol(tmp_path):
    for rel in ("experiments/notebooks/iiit-cvid-eda.ipynb", "experiments/notebooks/rq2-tib-eda.ipynb",
                "experiments/registry/protocols/led-ocr-ablation-x/cohort.json",
                "experiments/registry/protocols/tib-summ-v2/split.json"):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("train:1", encoding="utf-8")
    names = {p.name for p in sp.exposure_files(root=tmp_path, explicit=())}
    assert names == {"rq2-tib-eda.ipynb", "cohort.json"}


def test_empty_pool_raises():
    with pytest.raises(ValueError, match="empty pool"):
        sp.quotas({"short": 0, "medium": 0, "long": 0}, 10)
