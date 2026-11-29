"""Build the Colab notebook that fine-tunes YOLO11n and RT-DETR-R18vd on LVVO (protocol lvvo-ft-261115-v1).

Usage (from benchmark/): python experiments/scripts/build_lvvo_finetune_notebook.py
The notebook trains and selects checkpoints on val only. Test scoring is a separate step (phase 3).
"""

import ast
import base64
import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODULES = ["experiments/scripts/detection_tracking_qualification.py",
           "experiments/scripts/detection_scoring.py",
           "experiments/scripts/detection_runner.py",
           "experiments/scripts/lvvo_finetune_data.py",
           "experiments/scripts/yolo_finetune.py",
           "experiments/scripts/rtdetr_hf_finetune.py"]
FROZEN = {"split": "experiments/registry/datasets/lvvo-ft-split-261115.json",
          "protocol": "experiments/registry/protocols/lvvo-ft-261115-v1/protocol.json"}
# LVVO GT (COCO) from the 03a qualification output; embedded so the notebook needs no Drive folder from 03a.
GT_FILE = "experiments/outputs/dataset_eda/lvvo-1k-four-class/f049217c51c4/lvvo_gt_coco.json"
OUTPUT = ROOT / "experiments/notebooks/03a-ft-lvvo-finetune-colab.ipynb"


def cell(kind, source):
    value = dict(cell_type=kind, metadata={}, source=source.strip("\n").splitlines(True))
    if kind == "code":
        ast.parse(source)
        value.update(execution_count=None, outputs=[])
    return value


INTRO = r'''
# 03a-ft — Fine-tune detector trên LVVO (YOLO11n, RT-DETR-R18vd)

Protocol đã freeze: `lvvo-ft-261115-v1`. Notebook này **chỉ train và chọn checkpoint trên val**. Chấm test là bước riêng (phase 3), chạy đúng một lần sau khi train xong.

| | YOLO11n | RT-DETR-R18vd |
|---|---|---|
| Khởi tạo | `yolo11n.pt` (COCO) | `PekingU/rtdetr_r18vd` (COCO), head 4 lớp mới |
| Train | 100 epoch, patience 20 (Ultralytics), batch 16, imgsz 640, không lật | tối đa 100 epoch, early stop 15 theo val mAP, batch 8, fp16, AdamW lr 1e-4 / backbone 1e-5 |
| Chọn checkpoint | val mAP@[.50:.95] bằng `detection_scoring.py` | như bên trái |
| Seed | 0, 1, 2 | 0, 1, 2 |

Split theo nhóm video (617 / 190 / 193 ảnh). Code train chỉ đọc ảnh train và val; notebook kiểm tra điều này trước khi train. Claim: *model-held-out, reference previously inspected*.

**Cách chạy:** để `MODE = 'smoke'` chạy trước (3 epoch mỗi model, đo thời gian, ước tính GPU-giờ). Nếu ước tính ≤ 9 GPU-giờ, đổi `MODE = 'full'` và chạy lại toàn bộ notebook. Mọi trạng thái nằm trên Drive nên runtime bị ngắt thì chạy lại cell train để tiếp tục.

Kết quả: `MyDrive/DetTrack/<RUN_ID>/` (checkpoint đã chọn, lịch sử val, bảng, hình, manifest).
'''

SETUP = r'''
from pathlib import Path
import os, sys, json, hashlib, subprocess, time, shutil, platform
from datetime import datetime, timezone

# ============================ CẤU HÌNH ============================
MODE = 'full'               # 'smoke' = 3 epoch mỗi model để ước tính ngân sách; 'full' = train thật
RUN_ID = 'lvvo-ft-261115-v1'
SEEDS = [0, 1, 2]
GPU_BUDGET_HOURS = 9.0      # trần ban đầu
ALLOW_OVER_BUDGET = True    # user duyệt 2026-11-16 sau smoke ước tính 13.24 GPU-giờ (xấu nhất)
SESSION_HOURS = 3.0         # mỗi lần chạy: dừng sau epoch vượt mốc này, chạy lại notebook để tiếp tục
ONLY_JOBS = None            # None = tất cả; hoặc ví dụ ['yolo:0', 'rtdetr:0'] để chỉ chạy các job đó
# ===================================================================

assert MODE in ('smoke', 'full')
IN_COLAB = Path('/content').exists()
if IN_COLAB:
    from google.colab import drive
    drive.mount('/content/drive')
WORK = Path('/content/lvvoft') if IN_COLAB else Path.cwd() / 'lvvoft-work'
PERSIST = Path('/content/drive/MyDrive/DetTrack') if IN_COLAB else WORK / 'persistent'
OUT = PERSIST / RUN_ID
for p in (WORK, OUT, OUT / 'figures', OUT / 'tables'):
    p.mkdir(parents=True, exist_ok=True)
if os.environ.get('DT_SKIP_PIP') != '1':
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'ultralytics==8.4.190', 'pycocotools==2.0.11',
                    'transformers==4.57.6', 'timm', 'gdown', 'safetensors'], check=True)
import torch
GPU = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
DEVICE = 'cuda' if GPU else 'cpu'
print('MODE:', MODE, '| GPU:', GPU, '| torch', torch.__version__)
if GPU is None:
    # Protocol đăng ký train fp16 trên GPU; trên CPU AMP bị tắt (fp32) và 1 epoch RT-DETR mất ~1 giờ.
    if MODE == 'full':
        raise RuntimeError('Không có GPU: Runtime -> Change runtime type -> T4 GPU, rồi chạy lại. '
                           'Không train full trên CPU (lệch protocol fp16).')
    print('CẢNH BÁO: không có GPU; thời gian đo trên CPU không dùng được để ước tính ngân sách.')
'''

PAYLOAD = r'''
# Dữ liệu nhúng (không cần đọc): mã nguồn module, split, protocol và GT LVVO, nén gzip + base64.
# Cell sau giải nén và kiểm hash; mọi nội dung có thể xem lại trong repo benchmark.
PAYLOAD = '{payload}'
'''

EMBED = r'''
import base64, gzip
BUNDLE = json.loads(gzip.decompress(base64.b64decode(PAYLOAD)).decode('utf-8'))
SOURCES, FROZEN_TEXT = BUNDLE['sources'], BUNDLE['frozen']
print('Nhúng:', ', '.join(Path(n).name for n in SOURCES), '| split, protocol, GT')
for relative, source in SOURCES.items():
    path = WORK / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding='utf-8')
    (path.parent / '__init__.py').touch()
(WORK / 'experiments' / '__init__.py').touch()
sys.path.insert(0, str(WORK))
DIGESTS = {n: hashlib.sha256(s.encode()).hexdigest() for n, s in SOURCES.items()}
PROTOCOL = json.loads(FROZEN_TEXT['protocol'])
binding = OUT / 'source-code-identity.json'
if binding.exists() and json.loads(binding.read_text()) != DIGESTS:
    # Đổi mã khi đã có checkpoint train thật sẽ trộn hai phiên bản vào một run: cấm, trừ khi
    # đúng thay đổi đó (file, hash cũ -> hash mới) đã được ghi trong amendments của protocol.
    # Trước đó (chỉ có smoke ước tính ngân sách) thì ghi lại bản cũ và bind mã mới.
    old = json.loads(binding.read_text())
    changed = sorted(n for n in set(old) | set(DIGESTS) if old.get(n) != DIGESTS.get(n))
    registered = {(r['file'], r['from'], r['to']) for a in PROTOCOL.get('amendments', [])
                  for r in a.get('source_rebinds', [])}
    unregistered = [n for n in changed if (n, old.get(n), DIGESTS.get(n)) not in registered]
    if ((OUT / 'yolo').exists() or (OUT / 'rtdetr').exists()) and unregistered:
        raise ValueError(f'Mã nguồn thay đổi sau khi đã bắt đầu train, chưa đăng ký trong protocol: {unregistered}')
    shutil.copyfile(binding, OUT / f'source-code-identity-before-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.json')
    print('Mã nguồn đổi, bind lại mã mới (bản cũ đã lưu):', ', '.join(Path(n).name for n in changed))
binding.write_text(json.dumps(DIGESTS, indent=2))

SPLIT = json.loads(FROZEN_TEXT['split'])
assert hashlib.sha256(FROZEN_TEXT['split'].encode('utf-8')).hexdigest() == PROTOCOL['data']['split_manifest_sha256'], \
    'split manifest khác bản đã freeze trong protocol'
assert DIGESTS['experiments/scripts/detection_scoring.py'] == PROTOCOL['metric']['scorer_sha256'], \
    'detection_scoring.py khác bản đã freeze trong protocol'

import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from experiments.scripts import detection_tracking_qualification as q
from experiments.scripts import lvvo_finetune_data as fd
from experiments.scripts import yolo_finetune as yf
from experiments.scripts import rtdetr_hf_finetune as rf
try:
    display
except NameError:
    display = print
print('Protocol', PROTOCOL['name'], '| split', SPLIT['name'], '| sources verified')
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

# GT được nhúng sẵn trong notebook (không cần thư mục qualification 03a trên Drive).
assert hashlib.sha256(FROZEN_TEXT['gt'].encode('utf-8')).hexdigest() == SPLIT['inputs']['lvvo_gt_coco.json'], \
    'GT khác bản dùng để tạo split'
GT = json.loads(FROZEN_TEXT['gt'])

ITEMS = {r: fd.role_items(GT, SPLIT, r, IMAGE_ROOT) for r in ('train', 'val')}
test_ids = set(fd.ids_for(SPLIT, 'test'))
for role, items in ITEMS.items():
    assert not test_ids & {it['image_id'] for it in items}, f'ảnh test lọt vào {role}'
    missing = [it['path'] for it in items if not it['path'].exists()]
    assert not missing, f'thiếu ảnh {role}: {missing[:3]}'
    expected = sum(SPLIT['summary'][role]['boxes'].values())
    assert sum(len(it['annotations']) for it in items) == expected, f'số box {role} lệch manifest'
    assert len(items) == SPLIT['summary'][role]['images']

YOLO_DIR = WORK / 'yolo_dataset'
DATA_YAML = fd.write_yolo_dataset(GT, SPLIT, IMAGE_ROOT, YOLO_DIR)
for role in ('train', 'val'):
    assert fd.count_yolo_boxes(YOLO_DIR, role) == sum(SPLIT['summary'][role]['boxes'].values())
assert not any(p.stem in {im['file_name'][:-4] for im in GT['images'] if im['id'] in test_ids}
               for p in (YOLO_DIR / 'images').rglob('*')), 'ảnh test lọt vào dataset YOLO'
print({r: len(v) for r, v in ITEMS.items()}, 'ảnh | YOLO dataset:', DATA_YAML)
print(pd.DataFrame({r: SPLIT['summary'][r]['boxes'] for r in ('train', 'val', 'test')}))
'''

BUDGET = r'''
# Smoke: 3 epoch mỗi model (seed 0) trong thư mục riêng, đo thời gian, ước tính trường hợp xấu nhất
# (mỗi model chạy đủ 100 epoch x 3 seed). Kết quả smoke không dùng để chọn checkpoint.
gate_path = OUT / 'smoke-budget-gate.json'
if MODE == 'smoke':
    SMOKE = OUT / 'smoke'
    shutil.rmtree(SMOKE, ignore_errors=True)
    t0 = time.time()
    yf.train_seed(DATA_YAML, SMOKE / 'yolo', 0, ITEMS['val'], GT, device=DEVICE, epochs=3, plots=False)
    t_yolo = (time.time() - t0) / 3
    t0 = time.time()
    rf.train_seed(GT, ITEMS['train'], ITEMS['val'], SMOKE / 'rtdetr', 0, device=DEVICE, max_epochs=3)
    t_rt = (time.time() - t0) / 3
    worst = (t_yolo * yf.YOLO_TRAIN['epochs'] + t_rt * rf.RTDETR_TRAIN['max_epochs']) * len(SEEDS) / 3600
    gate = dict(gpu=GPU, sec_per_epoch=dict(yolo11n=round(t_yolo, 1), rtdetr_r18=round(t_rt, 1)),
                worst_case_gpu_hours=round(worst, 2), budget_hours=GPU_BUDGET_HOURS,
                ok=bool(GPU) and worst <= GPU_BUDGET_HOURS, measured_utc=datetime.now(timezone.utc).isoformat())
    gate_path.write_text(json.dumps(gate, indent=1))
    print(json.dumps(gate, indent=1))
    if not gate['ok']:
        print('DỪNG: ước tính vượt ngân sách hoặc không có GPU. Hỏi người duyệt trước khi chạy full.')
    else:
        print('Smoke đạt. Đổi MODE = "full" rồi chạy lại notebook.')
else:
    if not gate_path.exists():
        raise RuntimeError('Chưa có smoke trong RUN_ID này: chạy MODE="smoke" trước.')
    gate = json.loads(gate_path.read_text())
    if not gate['ok'] and not ALLOW_OVER_BUDGET:
        raise RuntimeError(f"Smoke ước tính {gate['worst_case_gpu_hours']} GPU-giờ > {GPU_BUDGET_HOURS}: cần duyệt.")
    print('Budget gate:', gate)
'''

SMOKE_VIEW = r'''
# Xem ước tính smoke: thời gian/epoch, GPU-giờ dự kiến từng model, so với trần, và val mAP 3 epoch smoke.
from IPython.display import Markdown
gate_path = OUT / 'smoke-budget-gate.json'
if not gate_path.exists():
    display(Markdown('**Chưa có smoke.** Chạy notebook với `MODE = "smoke"` trước.'))
else:
    gate = json.loads(gate_path.read_text())
    plan_epochs = dict(yolo11n=yf.YOLO_TRAIN['epochs'], rtdetr_r18=rf.RTDETR_TRAIN['max_epochs'])
    est = pd.DataFrame([dict(model=m, sec_per_epoch=s, epochs_toi_da=plan_epochs[m], seeds=len(SEEDS),
                             gio_moi_seed=round(s * plan_epochs[m] / 3600, 2),
                             gio_tong=round(s * plan_epochs[m] * len(SEEDS) / 3600, 2))
                        for m, s in gate['sec_per_epoch'].items()])
    total = est.gio_tong.sum()
    verdict = ('✅ **ĐẠT** — đổi `MODE = "full"` rồi chạy lại notebook.' if gate['ok'] else
               '⛔ **KHÔNG ĐẠT** — vượt trần hoặc không có GPU. Hỏi người duyệt trước khi chạy full.')
    display(Markdown(
        f"### Ước tính smoke\n"
        f"- GPU: `{gate['gpu']}` | đo lúc `{gate['measured_utc'][:19]}` UTC\n"
        f"- Trường hợp xấu nhất (mọi seed chạy đủ số epoch tối đa): **{total:.2f} GPU-giờ** / trần **{gate['budget_hours']:.0f}**\n"
        f"- Thực tế thường ít hơn vì YOLO (patience 20) và RT-DETR (patience 15) dừng sớm.\n\n{verdict}"))
    display(est.set_index('model'))

    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6))
    ax = axes[0]
    left = 0.0
    for (_, r), color in zip(est.iterrows(), ('#4C72B0', '#DD8452')):
        ax.barh(['GPU-giờ'], [r.gio_tong], left=left, color=color, label=f'{r.model}: {r.gio_tong:.2f} h')
        left += r.gio_tong
    ax.axvline(gate['budget_hours'], color='red', ls='--', label=f"trần {gate['budget_hours']:.0f} h")
    ax.set_xlim(0, max(left, gate['budget_hours']) * 1.15)
    ax.set_title('Ước tính trường hợp xấu nhất (3 seed)'); ax.legend(fontsize=8, loc='lower right')

    ax = axes[1]
    smoke_rows = []
    for model, hist in (('yolo11n', OUT / 'smoke' / 'yolo' / 'yolo11n_ft_seed0' / 'val_history.json'),
                        ('rtdetr_r18', OUT / 'smoke' / 'rtdetr' / 'rtdetr_r18_ft_seed0' / 'val_history.json')):
        if hist.exists():
            h = pd.DataFrame(json.loads(hist.read_text()))
            ax.plot(h.epoch, h.ap_50_95, marker='o', label=model)
            smoke_rows += [dict(model=model, epoch=int(e), val_map=round(m, 4), val_ap50=round(a, 4))
                           for e, m, a in zip(h.epoch, h.ap_50_95, h.ap50)]
    ax.axhline(0.087, color='gray', ls='--', label='zero-shot GroundingDINO (03a)')
    ax.xaxis.get_major_locator().set_params(integer=True)
    ax.set_xlabel('epoch smoke'); ax.set_ylabel('val mAP@[.50:.95]'); ax.set_title('Val mAP trong smoke (chỉ kiểm tra học được)')
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / 'figures' / 'smoke_estimate.png'); plt.show()
    if smoke_rows:
        display(Markdown('**Val mAP từng epoch smoke** (chỉ để thấy model đang học; không dùng chọn checkpoint):'))
        display(pd.DataFrame(smoke_rows).pivot(index='epoch', columns='model', values='val_map'))
        if all(r['val_map'] <= 0.01 for r in smoke_rows if r['epoch'] == max(x['epoch'] for x in smoke_rows)):
            display(Markdown('⚠️ val mAP gần 0 sau smoke: kiểm tra nhãn / class order trước khi chạy full.'))
'''

STATUS = r'''
# Tiến độ từng job đọc từ Drive (chạy lại bất cứ lúc nào). Job = model x seed; xen kẽ theo seed để
# nếu dừng giữa chừng vẫn có cặp YOLO/RT-DETR cùng seed.
JOBS = [(m, s) for s in SEEDS for m in ('yolo', 'rtdetr')]
if ONLY_JOBS:
    JOBS = [(m, s) for m, s in JOBS if f'{m}:{s}' in ONLY_JOBS]
RUN_DIRS = {'yolo': (OUT / 'yolo', 'yolo11n_ft_seed{}'), 'rtdetr': (OUT / 'rtdetr', 'rtdetr_r18_ft_seed{}')}
MAX_EPOCHS = {'yolo': yf.YOLO_TRAIN['epochs'], 'rtdetr': rf.RTDETR_TRAIN['max_epochs']}

def job_status():
    rows = []
    for m, s in [(m, s) for s in SEEDS for m in ('yolo', 'rtdetr')]:
        root, pattern = RUN_DIRS[m]
        d = root / pattern.format(s)
        hist = json.loads((d / 'val_history.json').read_text()) if (d / 'val_history.json').exists() else []
        done = json.loads((d / 'done.json').read_text()) if (d / 'done.json').exists() else None
        state = 'xong' if done else ('đang dở' if hist else 'chưa chạy')
        rows.append(dict(job=f'{m}:{s}', trang_thai=state, epoch_da_chay=len(hist), toi_da=MAX_EPOCHS[m],
                         val_map_tot_nhat=round(max((h['ap_50_95'] for h in hist), default=float('nan')), 4),
                         epoch_chon=done['selected_epoch'] if done else None,
                         dung_vi=(done.get('stop_reason') or 'ultralytics') if done else None))
    return pd.DataFrame(rows).set_index('job')

STATUS_TABLE = job_status()
display(STATUS_TABLE)
print(f"{(STATUS_TABLE.trang_thai == 'xong').sum()}/{len(STATUS_TABLE)} job xong")
'''

TRAIN = r'''
# Chạy các job chưa xong theo thứ tự. Mỗi epoch đã được lưu lên Drive, nên:
# - hết SESSION_HOURS: job đang chạy dừng sau epoch hiện tại ("paused"), các job sau không bắt đầu;
# - runtime bị ngắt: chạy lại notebook từ đầu, job dở tự tiếp tục từ epoch đã lưu.
if MODE != 'full':
    print('MODE = smoke: bỏ qua train thật.')
else:
    deadline = time.time() + SESSION_HOURS * 3600
    print(f'Phiên này chạy tối đa ~{SESSION_HOURS} giờ (dừng sau epoch vượt mốc).')
    for m, s in JOBS:
        if time.time() >= deadline:
            print('Hết thời gian phiên: các job còn lại để lần sau.')
            break
        t0 = time.time()
        if m == 'yolo':
            r = yf.train_seed(DATA_YAML, OUT / 'yolo', s, ITEMS['val'], GT, device=DEVICE, deadline=deadline, plots=False)
        else:
            r = rf.train_seed(GT, ITEMS['train'], ITEMS['val'], OUT / 'rtdetr', s, device=DEVICE, deadline=deadline)
        print(f"== {m}:{s} -> {r['status']} sau {(time.time() - t0) / 60:.1f} phút, {r['epochs_run']} epoch")
        if r['status'] == 'paused':
            break
    display(job_status())
'''

REPORT = r'''
# Kết quả val (chỉ dùng để chọn checkpoint, không phải kết quả chính) + manifest.
def ver(name):
    try:
        from importlib.metadata import version
        return version(name)
    except Exception:
        return None

def file_sha(path):
    path = Path(path)
    if path.is_dir():
        return {p.name: q.sha256_file(p) for p in sorted(path.iterdir()) if p.is_file()}
    return q.sha256_file(path)

def load_done():
    out = []
    for m, s in [(m, s) for s in SEEDS for m in ('yolo', 'rtdetr')]:
        root, pattern = RUN_DIRS[m]
        p = root / pattern.format(s) / 'done.json'
        if p.exists():
            out.append(json.loads(p.read_text()))
    return out

RESULTS = load_done() if MODE == 'full' else []
if MODE == 'full' and len(RESULTS) < 2 * len(SEEDS):
    print(f'Mới xong {len(RESULTS)}/{2 * len(SEEDS)} job: chạy lại notebook ở phiên sau để train tiếp; '
          'bảng val và manifest chỉ được tạo khi đủ cả 6 job.')
elif MODE == 'full':
    rows = pd.DataFrame([dict(model=r['model'], seed=r['seed'], val_map=r['val']['ap_50_95'], val_ap50=r['val']['ap50'])
                         for r in RESULTS])
    agg = rows.groupby('model').agg(val_map_mean=('val_map', 'mean'), val_map_sd=('val_map', 'std'),
                                    val_ap50_mean=('val_ap50', 'mean')).round(4)
    display(agg)
    rows.to_csv(OUT / 'tables' / 'val_selection_per_seed.csv', index=False)
    agg.to_csv(OUT / 'tables' / 'val_selection_summary.csv')

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, (model, sub) in zip(axes, (('yolo11n_ft', OUT / 'yolo'), ('rtdetr_r18_ft', OUT / 'rtdetr'))):
        for hist_path in sorted(sub.glob('*/val_history.json')):
            h = pd.DataFrame(json.loads(hist_path.read_text()))
            ax.plot(h.epoch, h.ap_50_95, label=hist_path.parent.name.split('_')[-1])
        ax.axhline(0.087, ls='--', c='gray', label='GroundingDINO zero-shot (03a, 1.000 ảnh)')
        ax.set_title(f'{model}: val mAP@[.50:.95] theo epoch'); ax.set_xlabel('epoch'); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / 'figures' / 'val_curves.png'); plt.show()

    zero_shot_floor = 0.087
    weak = [r for r in RESULTS if r['val']['ap_50_95'] <= zero_shot_floor]
    if weak:
        print('CẢNH BÁO: có seed không vượt zero-shot 0.087 trên val -> kiểm tra label/class order trước phase 3:',
              [(r['model'], r['seed']) for r in weak])

    manifest = dict(run_id=RUN_ID, mode=MODE, protocol=PROTOCOL['name'], finished_utc=datetime.now(timezone.utc).isoformat(),
                    gpu=GPU, python=platform.python_version(), budget_gate=gate,
                    libraries={n: ver(n) for n in ('torch', 'torchvision', 'transformers', 'ultralytics', 'pycocotools', 'numpy')},
                    yolo_train=yf.YOLO_TRAIN, rtdetr_train=rf.RTDETR_TRAIN, source_digests=DIGESTS,
                    split_manifest_sha256=PROTOCOL['data']['split_manifest_sha256'],
                    selected=[dict(model=r['model'], seed=r['seed'], selected_epoch=r['selected_epoch'],
                                   epochs_run=r['epochs_run'], stop_reason=r.get('stop_reason'),
                                   val=r['val'], sha256=file_sha(r['selected']), path=r['selected'],
                                   limit_val_still_rising=r.get('limit_val_still_rising_at_max_epochs'))
                              for r in RESULTS],
                    reportable=False, note='val selection only; test is scored once in phase 3')
    (OUT / 'train_manifest.json').write_text(json.dumps(manifest, indent=1, default=str))
    print('Manifest:', OUT / 'train_manifest.json')
'''


def build():
    sources = {m: (ROOT / m).read_text(encoding="utf-8") for m in MODULES}
    # read_text normalises CRLF -> LF, matching the LF-text hash frozen in the protocol.
    frozen = {k: (ROOT / v).read_text(encoding="utf-8") for k, v in FROZEN.items()}
    # GT is hashed as raw file bytes in the split manifest, so embed it without newline translation.
    frozen["gt"] = (ROOT / GT_FILE).read_bytes().decode("utf-8")
    blob = base64.b64encode(gzip.compress(json.dumps(dict(sources=sources, frozen=frozen)).encode("utf-8"), mtime=0))
    payload = PAYLOAD.replace("{payload}", blob.decode("ascii"))
    cells = [
        cell("markdown", INTRO), cell("code", SETUP), cell("code", payload), cell("code", EMBED),
        cell("markdown", "## 1. Dữ liệu\nArchive LVVO tải từ link tác giả (hash cố định); GT và split được nhúng sẵn trong notebook. "
                         "Kiểm tra: không ảnh test nào vào train/val hay dataset YOLO; số ảnh và box khớp manifest."),
        cell("code", DATA),
        cell("markdown", "## 2. Smoke và cổng ngân sách\nSmoke chạy 3 epoch mỗi model để ước tính GPU-giờ trường hợp xấu nhất. "
                         "Full từ chối chạy nếu chưa có smoke đạt trong cùng `RUN_ID`."),
        cell("code", BUDGET),
        cell("markdown", "### Xem ước tính smoke\nBảng thời gian/epoch, GPU-giờ dự kiến từng model so với trần, và val mAP qua 3 epoch smoke. "
                         "Cell này chỉ đọc file đã lưu nên chạy lại bất cứ lúc nào."),
        cell("code", SMOKE_VIEW),
        cell("markdown", "## 3. Train theo phiên (chỉ full)\n2 model × 3 seed = 6 job, xen kẽ theo seed. "
                         "Checkpoint được chọn theo val mAP@[.50:.95] của `detection_scoring.py`.\n\n"
                         "**Chia nhỏ việc train:** mỗi lần chạy notebook dùng tối đa `SESSION_HOURS` giờ rồi dừng sau epoch hiện tại; "
                         "lần sau chạy lại toàn bộ notebook, job dở tự tiếp tục. Muốn chỉ chạy vài job thì đặt `ONLY_JOBS`, "
                         "ví dụ `['rtdetr:1']`. Bảng tiến độ dưới đây đọc từ Drive."),
        cell("code", STATUS),
        cell("code", TRAIN),
        cell("markdown", "## 4. Kết quả val và manifest\nĐây chỉ là kết quả chọn checkpoint. Kết quả chính là test ở phase 3."),
        cell("code", REPORT),
    ]
    notebook = dict(cells=cells, nbformat=4, nbformat_minor=5, metadata=dict(
        kernelspec=dict(display_name="Python 3", language="python", name="python3"),
        language_info=dict(name="python"), colab=dict(provenance=[], gpuType="T4"), accelerator="GPU"))
    OUTPUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
    return OUTPUT


if __name__ == "__main__":
    print(build())
