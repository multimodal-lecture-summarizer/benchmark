"""Build the Colab notebook for the one-time held-out test of the LVVO fine-tune sub-track (phase 3).

Usage (from benchmark/): python experiments/scripts/build_lvvo_test_notebook.py
Reads the six checkpoints selected on val (run lvvo-ft-261115-v1) and the 03a zero-shot predictions from Drive,
predicts the 193 test images once, scores them with the frozen scorer and runs the registered paired bootstrap.
"""

import ast
import base64
import csv
import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODULES = ["experiments/scripts/detection_tracking_qualification.py",
           "experiments/scripts/detection_scoring.py",
           "experiments/scripts/detection_runner.py",
           "experiments/scripts/paired_bootstrap.py",
           "experiments/scripts/lvvo_finetune_data.py",
           "experiments/scripts/lvvo_test_eval.py"]
FROZEN = {"split": "experiments/registry/datasets/lvvo-ft-split-261115.json",
          "protocol": "experiments/registry/protocols/lvvo-ft-261115-v1/protocol.json",
          "lvvo_registry": "experiments/registry/datasets/lvvo-detection-protocol-261026.json",
          "zs_manifest": "experiments/registry/results/det-03a-261026-v1/full_manifest.json"}
QUAL_DIR = "experiments/outputs/dataset_eda/lvvo-1k-four-class/f049217c51c4"
# Vendored Florence-2 code used by 03a (same files); weights come from the HF repo and are hash-checked.
VENDOR_DIR = ROOT.parent / "multimodal-lecture-summarizer/ai_workers/modules/visual_v2/florence2_vendor"
VENDOR_CODE = ["configuration_florence2.py", "modeling_florence2.py", "processing_florence2.py"]
OUTPUT = ROOT / "experiments/notebooks/03a-ft-lvvo-test-colab.ipynb"


def cell(kind, source):
    value = dict(cell_type=kind, metadata={}, source=source.strip("\n").splitlines(True))
    if kind == "code":
        ast.parse(source)
        value.update(execution_count=None, outputs=[])
    return value


def test_units() -> dict[str, str]:
    """image_id -> split component for the test images (the bootstrap unit), from the hash-checked ledger."""
    split = json.loads((ROOT / FROZEN["split"]).read_text(encoding="utf-8"))
    ledger_path = ROOT / QUAL_DIR / "image_ledger.csv"
    assert hashlib.sha256(ledger_path.read_bytes()).hexdigest() == split["inputs"]["image_ledger.csv"], "ledger changed"
    group_to_comp = {g: root for root, c in split["components"].items() for g in c["groups"]}
    with open(ledger_path, newline="", encoding="utf-8") as fh:
        units = {r["image_id"]: group_to_comp[r["group"]] for r in csv.DictReader(fh)
                 if split["image_roles"][r["image_id"]] == "test"}
    assert len(units) == split["summary"]["test"]["images"]
    assert len(set(units.values())) == split["summary"]["test"]["components"]
    return units


INTRO = r'''
# 03a-ft — Chấm tập test một lần (phase 3)

Protocol `lvvo-ft-261115-v1`. Notebook này chấm **193 ảnh test** (31 nhóm video chưa thấy khi train), **đúng một lần**:

| Hệ | Nguồn dự đoán |
|---|---|
| YOLO11n-ft, RT-DETR-R18-ft × seed 0, 1, 2 | 6 checkpoint đã chọn trên val (`lvvo-ft-261115-v1`), kiểm hash với `train_manifest.json` |
| GroundingDINO-base, Florence-2 OVD (zero-shot) | Dự đoán của run 03a `det-03a-261026-v1` nếu còn trên Drive (kiểm hash, lọc còn 193 ảnh test); nếu không còn thì chạy lại trên 193 ảnh test bằng đúng adapter, prompt và ngưỡng của 03a |

Luật quyết định (đã đăng ký): paired bootstrap 10.000 lần theo nhóm của split; khác biệt chỉ được tính khi CI 95% loại 0 **và** |ΔmAP| ≥ 0,02. Mỗi seed so riêng, báo thêm quyết định đa số.

**Chỉ một lần:** trước dự đoán test đầu tiên, notebook ghi `test_lock.json` (hash checkpoint + danh sách ảnh). Runtime bị ngắt thì chạy lại: chỉ hoàn tất đúng các dự đoán đó. Sau khi có kết quả, không train lại hay chọn lại checkpoint.

Claim: *model-held-out, reference previously inspected*. Kết quả: `MyDrive/DetTrack/<RUN_ID>/`, kèm `bundle.zip` (bảng, hình, manifest; không có ảnh) để đưa vào repo.
'''

SETUP = r'''
from pathlib import Path
import os, sys, json, hashlib, subprocess, time, shutil, platform, zipfile
from datetime import datetime, timezone

# ============================ CẤU HÌNH ============================
RUN_ID = 'det-03a-ft-261115-v1'      # kết quả test
FT_RUN_ID = 'lvvo-ft-261115-v1'      # run train (checkpoint đã chọn)
ZS_RUN_ID = 'det-03a-261026-v1'      # run 03a (dự đoán zero-shot)
SEEDS = [0, 1, 2]
RESAMPLES = 10000
BOOT_SEED = 20261115                 # đăng ký trước khi chấm test
# ===================================================================

IN_COLAB = Path('/content').exists()
if IN_COLAB:
    from google.colab import drive
    drive.mount('/content/drive')
WORK = Path('/content/lvvotest') if IN_COLAB else Path.cwd() / 'lvvotest-work'
PERSIST = Path('/content/drive/MyDrive/DetTrack') if IN_COLAB else WORK / 'persistent'
OUT, FT, ZS = PERSIST / RUN_ID, PERSIST / FT_RUN_ID, PERSIST / ZS_RUN_ID
for p in (WORK, OUT, OUT / 'preds', OUT / 'figures', OUT / 'tables'):
    p.mkdir(parents=True, exist_ok=True)
if os.environ.get('DT_SKIP_PIP') != '1':
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'ultralytics==8.4.190', 'pycocotools==2.0.11',
                    'transformers==4.57.6', 'timm', 'einops', 'huggingface_hub', 'gdown', 'safetensors'], check=True)
import torch
GPU = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
print('GPU:', GPU, '| torch', torch.__version__)
if GPU is None and os.environ.get('DT_ALLOW_CPU') != '1':
    # Latency là chỉ số phụ đã đăng ký trên T4, giống 03a.
    raise RuntimeError('Không có GPU: Runtime -> Change runtime type -> T4 GPU, rồi chạy lại.')
'''

PAYLOAD = r'''
# Dữ liệu nhúng (không cần đọc): mã nguồn module, split, protocol, registry LVVO, manifest 03a, GT và nhóm test.
PAYLOAD = '{payload}'
'''

EMBED = r'''
import base64, gzip
BUNDLE = json.loads(gzip.decompress(base64.b64decode(PAYLOAD)).decode('utf-8'))
SOURCES, FROZEN_TEXT, VENDOR_CODE = BUNDLE['sources'], BUNDLE['frozen'], BUNDLE['vendor']
print('Nhúng:', ', '.join(Path(n).name for n in SOURCES))
for relative, source in SOURCES.items():
    path = WORK / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding='utf-8')
    (path.parent / '__init__.py').touch()
(WORK / 'experiments' / '__init__.py').touch()
FLORENCE_DIR = WORK / 'florence2_vendor'          # chỉ dùng khi phải chạy lại Florence OVD
FLORENCE_DIR.mkdir(exist_ok=True)
for name, source in VENDOR_CODE.items():
    (FLORENCE_DIR / name).write_bytes(source.encode('utf-8'))
sys.path.insert(0, str(WORK))

import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from experiments.scripts import detection_tracking_qualification as q
from experiments.scripts import detection_scoring as ds
from experiments.scripts import detection_runner as dr
from experiments.scripts import paired_bootstrap as pb
from experiments.scripts import lvvo_finetune_data as fd
from experiments.scripts import lvvo_test_eval as te
try:
    display
except NameError:
    display = print

DIGESTS = {n: hashlib.sha256(s.encode()).hexdigest() for n, s in {**SOURCES, **VENDOR_CODE}.items()}
PROTOCOL = json.loads(FROZEN_TEXT['protocol'])
SPLIT = json.loads(FROZEN_TEXT['split'])
REGISTRY = json.loads(FROZEN_TEXT['lvvo_registry'])
ZS_MANIFEST = json.loads(FROZEN_TEXT['zs_manifest'])
GT = json.loads(FROZEN_TEXT['gt'])
TEST_UNITS = json.loads(FROZEN_TEXT['test_units'])
assert hashlib.sha256(FROZEN_TEXT['split'].encode('utf-8')).hexdigest() == PROTOCOL['data']['split_manifest_sha256'], 'split khác bản freeze'
assert DIGESTS['experiments/scripts/detection_scoring.py'] == PROTOCOL['metric']['scorer_sha256'], 'scorer khác bản freeze'
assert hashlib.sha256(FROZEN_TEXT['gt'].encode('utf-8')).hexdigest() == SPLIT['inputs']['lvvo_gt_coco.json'], 'GT khác bản tạo split'
assert q.canonical_json_sha256(GT) == REGISTRY['gt_coco_canonical_sha256'] == ZS_MANIFEST['frozen_gt_sha']['lvvo'], 'GT khác GT của 03a'
LOCK = OUT / 'test_lock.json'
print('Binding mã nguồn:', te.check_source_binding(OUT / 'source-code-identity.json', DIGESTS, LOCK.exists(), PROTOCOL.get('amendments', [])))
TAX = REGISTRY['sub_tracks']['zero_shot_open_vocab']['prompts']      # taxonomy map của 03a cho mô hình open-vocab
THRESHOLD = REGISTRY['practical_threshold']
print('Protocol', PROTOCOL['name'], '| split', SPLIT['name'], '| GT = GT 03a | ngưỡng', THRESHOLD)
'''

CHECKPOINTS = r'''
# 6 checkpoint đã chọn trên val, kiểm hash với manifest lúc train.
manifest_path = FT / 'train_manifest.json'
if not manifest_path.exists():
    raise FileNotFoundError(f'Thiếu {manifest_path}: chạy xong notebook train (đủ 6 job) trước.')
TRAIN_MANIFEST = json.loads(manifest_path.read_text())
CKPTS = te.selected_checkpoints(TRAIN_MANIFEST, FT_RUN_ID, FT, SEEDS)
checks = te.verify_checkpoints(CKPTS)
display(pd.DataFrame([dict(id=c['id'], epoch=c['selected_epoch'], val_map=round(c['val_map'], 4), hash_ok=checks[c['id']]) for c in CKPTS]).set_index('id'))
bad = [k for k, ok in checks.items() if not ok]
if bad:
    raise ValueError(f'Checkpoint thiếu hoặc khác hash lúc train: {bad}. Không chấm test.')
'''

DATA = r'''
LVVO_FILE_ID = '1oVufdcjhs76uDmEGu63vywKUXy5ZQSVF'
ARCHIVE_SHA = 'f049217c51c45d532f394d7082e69da95397dee106fede1d743ff3dee80bf7cf'
archive = WORK / 'lvvo' / 'LVVO_1k_withCategories.zip'
archive.parent.mkdir(parents=True, exist_ok=True)
if os.environ.get('DT_LVVO_ZIP') and not archive.exists():
    shutil.copyfile(os.environ['DT_LVVO_ZIP'], archive)
if not archive.exists():
    import gdown
    if not gdown.download(id=LVVO_FILE_ID, output=str(archive), quiet=True):
        raise ConnectionError('Không tải được LVVO')
assert q.sha256_file(archive) == ARCHIVE_SHA, 'archive LVVO khác bản đã freeze'
q.safe_extract(archive, WORK / 'lvvo' / 'source')
IMAGE_ROOT = WORK / 'lvvo' / 'source' / 'LVVO_1k_withCategories' / 'images'

TEST = fd.role_items(GT, SPLIT, 'test', IMAGE_ROOT)
TEST_IDS = [it['image_id'] for it in TEST]
assert len(TEST) == SPLIT['summary']['test']['images'], 'số ảnh test lệch manifest'
assert sum(len(it['annotations']) for it in TEST) == sum(SPLIT['summary']['test']['boxes'].values()), 'số box test lệch manifest'
assert not set(TEST_IDS) & set(fd.ids_for(SPLIT, 'train') + fd.ids_for(SPLIT, 'val')), 'ảnh test trùng train/val'
missing = [str(it['path']) for it in TEST if not it['path'].exists()]
assert not missing, f'thiếu ảnh test: {missing[:3]}'
ITEMS = [(it['image_id'], it['path'], (it['width'], it['height'])) for it in TEST]
UNITS = [TEST_UNITS[str(i)] for i in TEST_IDS]
print(f'{len(TEST)} ảnh test, {len(set(UNITS))} nhóm (đơn vị bootstrap) | box:', SPLIT['summary']['test']['boxes'])
'''

BASELINES = r'''
# Zero-shot: nếu dự đoán của 03a còn trên Drive và khớp hash thì dùng lại (lọc còn ảnh test);
# nếu không còn thì chạy lại trên ảnh test ở bước 4 bằng đúng adapter, prompt và ngưỡng của 03a.
# File có mặt nhưng sai hash thì dừng: không lặng lẽ thay bằng bản chạy lại.
ZS_ROWS, ZS_SOURCE = {}, {}
for b in te.BASELINES:
    name = f'full_{b}_D-A.jsonl'
    path = ZS / 'preds' / name
    if path.exists():
        assert te.sha256_file(path) == ZS_MANIFEST['preds_sha256'][name], f'{name} khác bản 03a đã ghi trong manifest'
        rows = te.restrict_rows(dr.read_rows(path), TEST_IDS)
        assert sorted(r['image_id'] for r in rows) == sorted(TEST_IDS), f'{b}: thiếu ảnh test trong dự đoán 03a'
        ZS_ROWS[b] = rows
        ZS_SOURCE[b] = dict(kind='03a_predictions', sha256=ZS_MANIFEST['preds_sha256'][name])
    else:
        ZS_SOURCE[b] = dict(kind='rerun_with_03a_settings', sha256='rerun:' + DIGESTS['experiments/scripts/detection_runner.py'])
# Prompt của 03a cho D-A: GroundingDINO nhận mọi cụm từ trong một prompt; Florence OVD một cụm từ mỗi lớp.
ZS_PHRASES = {'grounding_dino_base': [p for ps in TAX.values() for p in ps],
              'florence2_base_ovd': [ps[0] for ps in TAX.values()]}
if ZS_SOURCE['florence2_base_ovd']['kind'] == 'rerun_with_03a_settings':
    from huggingface_hub import hf_hub_download
    for name in ('model.safetensors', 'config.json', 'preprocessor_config.json', 'tokenizer.json', 'tokenizer_config.json', 'vocab.json'):
        if not (FLORENCE_DIR / name).exists():
            shutil.copyfile(hf_hub_download('microsoft/Florence-2-base', name), FLORENCE_DIR / name)
    FLORENCE_VERIFY = dr.verify_florence_assets(FLORENCE_DIR)
    assert all(FLORENCE_VERIFY.values()), f'Florence-2 khác bản 03a: {FLORENCE_VERIFY}'
display(pd.DataFrame(ZS_SOURCE).T)
'''

INFER = r'''
# Dự đoán test cho 6 checkpoint (và zero-shot nếu phải chạy lại). Khóa ghi TRƯỚC dự đoán đầu tiên và ghim cả
# nguồn của từng baseline; chạy lại chỉ hoàn tất đúng các dự đoán này.
LOCK_ITEMS = CKPTS + [dict(id=b, sha256=s['sha256']) for b, s in ZS_SOURCE.items()]
lock = te.write_or_check_lock(LOCK, LOCK_ITEMS, TEST_IDS)
print('Khóa test:', lock['status'], '| tạo lúc', lock['created_utc'])
RUN_INFO_PATH = OUT / 'tables' / 'run_info.json'
RUN_INFO = json.loads(RUN_INFO_PATH.read_text()) if RUN_INFO_PATH.exists() else {}
for ck in CKPTS:
    cand = te.make_candidate(ck)
    path = OUT / 'preds' / f'{cand.id}.jsonl'
    if len(dr.read_rows(path)) >= len(ITEMS) and cand.id in RUN_INFO:
        print(cand.id, 'đã có dự đoán, bỏ qua'); continue
    ad = dr.build_adapter(cand, 'cuda' if GPU else 'cpu')
    # run_track reports absolute peak memory; memory left by an earlier model would inflate it, so the
    # footprint of this checkpoint is also recorded above the level measured before it was loaded.
    base_mb = round(torch.cuda.memory_allocated() / 1e6, 1) if GPU else None
    t0 = time.time()
    try:
        ad.load()
        info = dr.run_track(ad, ITEMS, path)
        info['load_s'] = round(time.time() - t0, 1)
    finally:
        ad.close()
        del ad
    if GPU and info.get('peak_vram_mb') is not None:
        info['vram_above_baseline_mb'] = round(info['peak_vram_mb'] - base_mb, 1)
    RUN_INFO[cand.id] = dict(info, gpu=GPU, half=cand.params['half'], sha256=ck['sha256'])
    RUN_INFO_PATH.write_text(json.dumps(RUN_INFO, indent=1))
    print(cand.id, info)

for b, src in ZS_SOURCE.items():
    if src['kind'] != 'rerun_with_03a_settings':
        continue
    path = OUT / 'preds' / f'{b}.jsonl'
    if not (len(dr.read_rows(path)) >= len(ITEMS) and b in RUN_INFO):
        cand = next(c for c in dr.CANDIDATES if c.id == b)       # cùng định nghĩa ứng viên với 03a
        ad = dr.build_adapter(cand, 'cuda' if GPU else 'cpu', florence_dir=FLORENCE_DIR, phrases=ZS_PHRASES[b])
        base_mb = round(torch.cuda.memory_allocated() / 1e6, 1) if GPU else None
        t0 = time.time()
        try:
            ad.load()
            info = dr.run_track(ad, ITEMS, path)
            info['load_s'] = round(time.time() - t0, 1)
        finally:
            ad.close()
            del ad
        if GPU and info.get('peak_vram_mb') is not None:
            info['vram_above_baseline_mb'] = round(info['peak_vram_mb'] - base_mb, 1)
        RUN_INFO[b] = dict(info, gpu=GPU, source=src['kind'], phrases=ZS_PHRASES[b])
        RUN_INFO_PATH.write_text(json.dumps(RUN_INFO, indent=1))
        print(b, info)
    ZS_ROWS[b] = dr.read_rows(path)
'''

SCORE = r'''
# Chấm bằng scorer đã freeze; ảnh lỗi giữ GT và tính là bỏ sót (cùng chính sách 03a).
ROWS = {ck['id']: dr.read_rows(OUT / 'preds' / f"{ck['id']}.jsonl") for ck in CKPTS}
ROWS.update(ZS_ROWS)
VOCAB = {**{ck['id']: 'closed' for ck in CKPTS}, **{b: 'open' for b in te.BASELINES}}
SCORES = {k: dr.score_track(GT, rows, VOCAB[k], TAX, image_ids=TEST_IDS, score_less=(k == 'florence2_base_ovd'))
          for k, rows in ROWS.items()}
classes = [c['name'] for c in GT['categories']]
table = []
for k, s in SCORES.items():
    ck = next((c for c in CKPTS if c['id'] == k), None)
    kind = 'fine-tuned' if ck else ('zero-shot (dự đoán 03a)' if ZS_SOURCE[k]['kind'] == '03a_predictions' else 'zero-shot (chạy lại, thiết lập 03a)')
    table.append(dict(system=k, model=ck['model'] if ck else k, seed=ck['seed'] if ck else None,
                      kind=kind, mAP=s['scored']['ap_50_95'], AP50=s['scored']['ap50'],
                      AP_m=s['scored']['ap_medium'], AP_l=s['scored']['ap_large'],
                      **{f'AP_{c}': s['per_class_ap'].get(c) for c in classes},
                      failed=s['n_failed'] + s['n_not_attempted'], score_less=s['score_less'],
                      lat_med_ms=s['latency'].get('median_ms'), lat_p95_ms=s['latency'].get('p95_ms'),
                      vram_mb=RUN_INFO.get(k, {}).get('vram_above_baseline_mb')))
TABLE = pd.DataFrame(table).set_index('system')
display(TABLE.round(4))
SUMMARY = pd.DataFrame(te.seed_summary(SCORES, CKPTS)).set_index('model')
display(SUMMARY.round(4))
TABLE.to_csv(OUT / 'tables' / 'test_per_system.csv'); SUMMARY.to_csv(OUT / 'tables' / 'test_seed_summary.csv')
for k, s in SCORES.items():
    assert s['n_images'] == len(TEST_IDS)
    if s['n_failed'] or s['n_not_attempted']:
        print('CẢNH BÁO', k, 'ảnh lỗi/thiếu:', s['n_failed'], s['n_not_attempted'], s['failure_reasons'])
'''

BOOT = r'''
# Paired bootstrap: cùng ma trận resample cho mọi hệ, đơn vị = nhóm của split.
MULT = pb.cluster_multiplicities(len(TEST_IDS), UNITS, RESAMPLES, BOOT_SEED)
needed = {k for _, a, b in te.registered_pairs(SEEDS) for k in (a, b)}
SERIES = {}
for k in sorted(needed):
    cache = te.detection_cache(GT, ROWS[k], VOCAB[k], TAX, TEST_IDS)
    assert abs(cache.metrics()['map_50_95'] - SCORES[k]['scored']['ap_50_95']) < 1e-9, f'{k}: cache lệch pycocotools'
    t0 = time.time()
    SERIES[k] = pb.metric_series(cache.map_fn(), MULT)
    print(f'  {k}: {RESAMPLES} resample trong {time.time() - t0:.0f}s', flush=True)
OUTCOME = te.decide_all(SERIES, SEEDS, THRESHOLD)
PAIRS = pd.DataFrame(OUTCOME['rows'])
display(PAIRS[['comparison', 'system_a', 'system_b', 'map_a', 'map_b', 'delta', 'delta_lo', 'delta_hi', 'verdict']].round(4))
display(pd.DataFrame({k: dict(per_seed=', '.join(v['per_seed']), majority=v['majority']) for k, v in OUTCOME['decisions'].items()}).T)
PAIRS.to_csv(OUT / 'tables' / 'test_pairs.csv', index=False)
(OUT / 'tables' / 'test_decisions.json').write_text(json.dumps(OUTCOME['decisions'], indent=1))
'''

REPORT = r'''
# Hình, manifest (reportable) và bundle.zip để đưa vào repo.
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
a = axes[0]
names = ['yolo11n_ft', 'rtdetr_r18_ft']
a.bar(names, SUMMARY.loc[names, 'ap_50_95_mean'], yerr=SUMMARY.loc[names, 'ap_50_95_sd'], capsize=5, label='fine-tuned (mean ± SD, 3 seed)')
for b, ls in zip(te.BASELINES, ('--', ':')):
    a.axhline(TABLE.loc[b, 'mAP'], ls=ls, c='gray', label=f'{b} zero-shot' + (' (score-less)' if TABLE.loc[b, 'score_less'] else ''))
a.set_ylabel('test mAP@[.50:.95]'); a.set_ylim(0, 1); a.set_title('193 ảnh test (31 nhóm video)'); a.legend(fontsize=8)
a = axes[1]
y = np.arange(len(PAIRS))
a.errorbar(PAIRS.delta, y, xerr=[PAIRS.delta - PAIRS.delta_lo, PAIRS.delta_hi - PAIRS.delta], fmt='o', capsize=3)
a.axvline(0, c='k', lw=.8); a.axvspan(-THRESHOLD, THRESHOLD, color='gray', alpha=.15, label=f'|Δ| < {THRESHOLD}')
a.set_yticks(y, [f"{r.system_a} − {r.system_b}" for r in PAIRS.itertuples()], fontsize=7); a.invert_yaxis()
a.set_xlabel('ΔmAP (CI 95%, bootstrap theo nhóm)'); a.legend(fontsize=8)
fig.tight_layout(); fig.savefig(OUT / 'figures' / 'test_map_and_pairs.png', dpi=110); plt.show()

def ver(name):
    try:
        from importlib.metadata import version
        return version(name)
    except Exception:
        return None

manifest = dict(run_id=RUN_ID, protocol=PROTOCOL['name'], claim_label=PROTOCOL['claim_label'], reportable=True,
                finished_utc=datetime.now(timezone.utc).isoformat(), gpu=GPU, python=platform.python_version(),
                libraries={n: ver(n) for n in ('torch', 'transformers', 'ultralytics', 'pycocotools', 'numpy')},
                test_lock=json.loads(LOCK.read_text()), n_test_images=len(TEST_IDS), n_units=len(set(UNITS)),
                bootstrap=dict(resamples=RESAMPLES, seed=BOOT_SEED, unit='split component', threshold=THRESHOLD),
                checkpoints=[{k: str(v) if k == 'path' else v for k, v in c.items()} for c in CKPTS],
                zero_shot_source=dict(run_id=ZS_RUN_ID, per_baseline=ZS_SOURCE, phrases=ZS_PHRASES,
                                      note='03a_predictions = 03a predictions on all 1,000 images restricted to the test images; '
                                           'rerun_with_03a_settings = same adapter, prompts and thresholds as 03a, run on the test images'),
                preds_sha256={p.name: te.sha256_file(p) for p in sorted((OUT / 'preds').glob('*.jsonl'))},
                source_digests=DIGESTS, run_info=RUN_INFO,
                results=dict(per_system=TABLE.reset_index().to_dict('records'), seed_summary=SUMMARY.reset_index().to_dict('records'),
                             decisions=OUTCOME['decisions']),
                note='test split scored once; numbers are not comparable to 03a full-cohort numbers (different denominator)')
(OUT / 'test_manifest.json').write_text(json.dumps(manifest, indent=1, default=str))
bundle = OUT / 'bundle.zip'
with zipfile.ZipFile(bundle, 'w', zipfile.ZIP_DEFLATED) as z:
    for p in [OUT / 'test_manifest.json', LOCK, OUT / 'source-code-identity.json',
              *sorted((OUT / 'tables').glob('*')), *sorted((OUT / 'figures').glob('*'))]:
        z.write(p, p.relative_to(OUT).as_posix())
print('Manifest:', OUT / 'test_manifest.json', '| bundle:', bundle)
if IN_COLAB:
    from google.colab import files
    files.download(str(bundle))
'''


def build():
    sources = {m: (ROOT / m).read_text(encoding="utf-8") for m in MODULES}
    frozen = {k: (ROOT / v).read_text(encoding="utf-8") for k, v in FROZEN.items()}
    frozen["gt"] = (ROOT / QUAL_DIR / "lvvo_gt_coco.json").read_bytes().decode("utf-8")   # raw bytes: hashed as-is in the split
    frozen["test_units"] = json.dumps(test_units())
    vendor = {n: (VENDOR_DIR / n).read_bytes().decode("utf-8") for n in VENDOR_CODE}
    blob = base64.b64encode(gzip.compress(json.dumps(dict(sources=sources, frozen=frozen, vendor=vendor)).encode("utf-8"), mtime=0))
    cells = [
        cell("markdown", INTRO), cell("code", SETUP), cell("code", PAYLOAD.replace("{payload}", blob.decode("ascii"))),
        cell("code", EMBED),
        cell("markdown", "## 1. Checkpoint đã chọn\nĐọc `train_manifest.json` của run train; dừng nếu thiếu job hoặc hash khác lúc train."),
        cell("code", CHECKPOINTS),
        cell("markdown", "## 2. Ảnh test\n193 ảnh của 31 nhóm video; kiểm số ảnh, số box và không trùng train/val."),
        cell("code", DATA),
        cell("markdown", "## 3. Nguồn zero-shot\nDùng dự đoán gốc của 03a nếu còn trên Drive (kiểm hash); nếu không thì đánh dấu chạy lại ở bước 4 "
                         "bằng đúng adapter, prompt và ngưỡng của 03a (Florence-2 kiểm hash với bản của sản phẩm)."),
        cell("code", BASELINES),
        cell("markdown", "## 4. Dự đoán test (một lần)\nGhi khóa rồi chạy 6 checkpoint (và zero-shot nếu cần chạy lại), batch 1, đo latency và VRAM trên T4."),
        cell("code", INFER),
        cell("markdown", "## 5. Điểm\nmAP@[.50:.95], AP50, AP theo lớp, AP_m/AP_l; mỗi model fine-tune báo mean ± SD qua 3 seed."),
        cell("code", SCORE),
        cell("markdown", "## 6. So sánh cặp đã đăng ký\nYOLO11n-ft và RT-DETR-R18-ft so với GroundingDINO; RT-DETR-R18-ft so với YOLO11n-ft (cùng seed). "
                         "Florence OVD chỉ báo điểm, không xếp hạng (score-less)."),
        cell("code", BOOT),
        cell("markdown", "## 7. Hình, manifest và bundle\n`bundle.zip` tự tải xuống: gửi file này để đưa kết quả vào repo."),
        cell("code", REPORT),
    ]
    notebook = dict(cells=cells, nbformat=4, nbformat_minor=5, metadata=dict(
        kernelspec=dict(display_name="Python 3", language="python", name="python3"),
        language_info=dict(name="python"), colab=dict(provenance=[], gpuType="T4"), accelerator="GPU"))
    OUTPUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
    return OUTPUT


if __name__ == "__main__":
    print(build())
