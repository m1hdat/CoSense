"""Sinh PREDICT_3SEED_DEV_kaggle.ipynb (bấm Run All, không điền path) từ notebooks/PREDICT_kaggle.ipynb.

python -X utf8 scripts/week9/dat/build_notebook.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / 'notebooks/PREDICT_kaggle.ipynb'
TARGET = Path(__file__).with_name('PREDICT_3SEED_DEV_kaggle.ipynb')

INTRO = '''# CoSense tuần 9: PREDICT trung bình 3 seed trên dev, NN + PV

**Không cần điền hay sửa gì.** Không train.

1. Add Input đủ 3 Dataset: `minhdat27/cosense-data`, `minhdat27/nn-b2-output`, `jamel27/pv-b2-output`.
2. Bật **GPU T4** và **Internet**.
3. **Save Version → Save & Run All**, chờ dòng `WEEK9_DONE`.
4. Trong Output, tải `week9_dat_results.zip` và gửi lại cùng link saved version.

ZIP chỉ có ID, điểm dự đoán, metric dev và thời gian; không có câu, gold hay model. Notebook không đọc internal test để chấm.'''

PREPARE = '''# Tách dev từ bundle đóng băng: input inference chỉ giữ cột đặc trưng, không gold/Std
import torch
if not torch.cuda.is_available():
    raise RuntimeError('Chưa bật GPU: Settings → Accelerator → GPU T4.')
DEV_DIR = Path('/kaggle/working/dev_input')
DEV_ROWS = {'nn': 504, 'pv': 231}
DEV_INPUTS, DEV_GOLD = {}, {}
DEV_DIR.mkdir(parents=True, exist_ok=True)
for task, expected in DEV_ROWS.items():
    folder = locate_frozen_task('/kaggle/input', task, '/kaggle/working')
    dev_ids = set(load_frozen_task(folder, task, '/kaggle/working')[1]['partitions']['dev'])
    fields = ['ContextID', SCHEMAS[task]['target'], *SCHEMAS[task]['parts'], 'Context']
    DEV_GOLD[task] = str(folder / f'en-{task}-train.tsv')
    with open(DEV_GOLD[task], encoding='utf-8-sig', newline='') as stream:
        rows = [r for r in csv.DictReader(stream, delimiter='\\t') if r['ContextID'] in dev_ids]
    if len(rows) != expected or len(dev_ids) != expected:
        raise ValueError(f'{task}: cần {expected} dòng dev, thấy {len(rows)}. Kiểm lại Dataset cosense-data.')
    DEV_INPUTS[task] = str(DEV_DIR / f'{task}_dev_unlabeled.tsv')
    with open(DEV_INPUTS[task], 'w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fields, delimiter='\\t', lineterminator='\\n', extrasaction='ignore')
        writer.writeheader(); writer.writerows(rows)
    print('DEV_INPUT_READY:', task, len(rows), 'dòng')'''

FINISH = '''# Đối chiếu với dự đoán dev lúc train, chấm dev, đóng gói kết quả nhỏ
import zipfile
summary = {}
for task in TASKS:
    columns = ['pred_' + o for o in SCHEMAS[task]['labels']]
    manifest = json.loads((OUTPUT_ROOT / task / 'ENSEMBLE_MANIFEST.json').read_text(encoding='utf-8'))
    frames, replay = {'mean3': ensembles[task]}, {}
    for seed in SEEDS:
        got = pd.read_csv(OUTPUT_ROOT / task / f'seed{seed}/predictions.tsv', sep='\\t', dtype={'context_id': str})
        frames[f'seed{seed}'] = got.assign(target=ensembles[task]['target'].to_numpy())
        reference = Path(SEED_MODELS[task][seed]) / 'dev/predictions.tsv'
        if reference.is_file():
            ref = pd.read_csv(reference, sep='\\t', dtype={'context_id': str}).set_index('context_id').loc[got['context_id']]
            gap = np.abs(got[columns].to_numpy(float) - ref[columns].to_numpy(float))
            replay[seed] = dict(max_difference=float(gap.max()), matches_four_decimals=bool((gap <= 5e-5).all()))
    metrics = {}
    for name, frame in frames.items():
        outputs = evaluate(with_gold(frame, DEV_GOLD[task], task), task)[0]['outputs']
        metrics[name] = {o: dict(spearman=v['spearman']['value'], rmse=v['rmse']) for o, v in outputs.items()}
    summary[task] = dict(rows=len(ensembles[task]), fallback_rows=manifest['fallback_rows'], replay=replay, dev_metrics=metrics,
                         seconds={s: r['elapsed_seconds'] for s, r in manifest['seed_runs'].items()},
                         device=torch.cuda.get_device_name(0))
    print(task, json.dumps(summary[task], ensure_ascii=False, indent=1))
dump(OUTPUT_ROOT / 'WEEK9_SUMMARY.json', summary)
RESULT_ZIP = Path('/kaggle/working/week9_dat_results.zip')
with zipfile.ZipFile(RESULT_ZIP, 'w', zipfile.ZIP_DEFLATED) as archive:
    for path in sorted(OUTPUT_ROOT.rglob('*')):
        if path.is_file():
            archive.write(path, path.relative_to(OUTPUT_ROOT).as_posix())
if not all(r['matches_four_decimals'] for s in summary.values() for r in s['replay'].values()):
    print('CANH_BAO: có seed lệch quá 4 chữ số so với lúc train; vẫn gửi ZIP để kiểm.')
print('WEEK9_DONE: tải', RESULT_ZIP)'''


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f'Cần đúng 1 lần xuất hiện: {old}')
    return text.replace(old, new)


def build():
    nb = json.loads(SOURCE.read_text(encoding='utf-8'))
    cells = [''.join(c['source']) for c in nb['cells']]
    config = replace_once(cells[1], '# CHỈ ĐIỀN INPUT_PATHS (dùng Copy file path trong Input Kaggle)', '# Cấu hình tự động; không cần điền')
    config = replace_once(config, """INPUT_PATHS = {'nn': r"", 'pv': r""}   #""", 'INPUT_PATHS = DEV_INPUTS   #')
    # Chấm ở ô cuối nên không truyền file có gold vào bước inference.
    order = [('markdown', INTRO), ('code', cells[2]), ('code', cells[3]), ('code', PREPARE), ('code', config)]
    order += [('code', s) for s in cells[4:9]] + [('code', FINISH)]
    nb['cells'] = []
    for i, (kind, source) in enumerate(order):
        cell = dict(cell_type=kind, id=f'week9-{i}', metadata={}, source=source.splitlines(keepends=True))
        if kind == 'code':
            cell.update(execution_count=None, outputs=[])
        nb['cells'].append(cell)
    nb['metadata'].pop('cosense', None)
    return json.dumps(nb, ensure_ascii=False, indent=1) + '\n'


if __name__ == '__main__':
    TARGET.write_text(build(), encoding='utf-8', newline='\n')
    print('Đã ghi', TARGET.name)
