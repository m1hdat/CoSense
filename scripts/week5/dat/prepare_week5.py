"""Project historical test features only and prepare two inference notebooks.

Gold/Std cells are never selected, parsed as numbers, printed or evaluated.
"""
import argparse
import ast
import copy
import csv
import hashlib
import io
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code(text):
    ast.parse(text)
    return dict(cell_type='code', metadata={}, source=text.splitlines(keepends=True), outputs=[], execution_count=None)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--reference-root', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    ref, out = Path(args.reference_root), Path(args.output)
    if out.exists() and any(p.name not in ['nn_test_unlabeled.tsv', 'pv_test_unlabeled.tsv'] for p in out.iterdir()):
        raise ValueError('Choose an empty output directory; do not overwrite completed inputs')
    out.mkdir(parents=True, exist_ok=True)
    manifest_out = dict(purpose='week5_unlabeled_test_rehearsal', test_metrics_computed=False,
                        frozen_protocol='historical NN504/PV231 dev; test NN507/PV236', tasks={})
    for task, target, parts, count in [('nn', 'Compound', ['Mod', 'Head'], 507),
                                       ('pv', 'ParticleVerb', ['Base', 'Particle'], 236)]:
        source = ref / f'data/train/en-{task}-train.tsv'
        mp = ref / f'data/splits/{task}/split_manifest.json'
        m = json.loads(mp.read_text(encoding='utf-8-sig'))
        assert digest(source) == m['source_sha256']
        ids = list(map(str, m['partitions']['test']))
        wanted = set(ids)
        assert len(ids) == len(wanted) == count and m['seed'] == 42
        assert not wanted & set(m['partitions']['train']) and not wanted & set(m['partitions']['dev'])
        fields = ['ContextID', target, *parts, 'Context']
        selected = {}
        with source.open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.reader(stream, delimiter='\t')
            header = next(reader)
            indices = [header.index(f) for f in fields]
            id_index = header.index('ContextID')
            for row in reader:
                cid = row[id_index]
                if cid in wanted:
                    if cid in selected:
                        raise ValueError('Duplicate test ID')
                    # Project only feature columns. Never inspect the gold/Std cells.
                    selected[cid] = [row[i] for i in indices]
        assert set(selected) == wanted
        target_path = out / f'{task}_test_unlabeled.tsv'
        stream = io.StringIO(newline='')
        writer = csv.writer(stream, delimiter='\t', lineterminator='\n')
        writer.writerow(fields)
        writer.writerows(selected[i] for i in ids)
        payload = stream.getvalue().encode('utf-8')
        if target_path.exists():
            assert target_path.read_bytes() == payload, 'Preserve input with different contents'
        else:
            target_path.write_bytes(payload)
        info = dict(rows=count, columns=fields, input_sha256=digest(target_path),
                    source_data_sha256=digest(source), source_manifest_sha256=digest(mp),
                    id_order='frozen test manifest order', no_gold_or_std_columns=True)
        manifest_out['tasks'][task] = info
        number = '01' if task == 'nn' else '02'
        baseline = ROOT / f'scripts/week4/dat/{"02" if task == "nn" else "03"}_PREDICT_{task.upper()}_B2_seed43.ipynb'
        notebook = copy.deepcopy(json.loads(baseline.read_text(encoding='utf-8')))
        notebook['cells'][0]['source'] = [f'# Tuần 5 — PREDICT {task.upper()} test không gold, B2 seed43\n',
            f'{count} test rows thuộc frozen bundle lịch sử; không train, không chấm điểm test.\n',
            'Điền hai path ở ô code đầu. Dùng Dataset model tuần 4 và Dataset TSV test mới.\n']
        notebook['cells'][1] = code(f'''# CHỈ ĐIỀN HAI PATH (Copy file path trong Input Kaggle)
from pathlib import Path
import hashlib
MODEL_PATH = r""  # models_seeds43_44 của task {task}, hoặc model ZIP/thư mục B2 seed43
INPUT_PATH = r""  # FILE {task}_test_unlabeled.tsv trong Dataset input tuần 5

TASK = {task!r}
MODEL_PREFIX = '{task.upper()}_B2_seed43_full/'
OUTPUT_DIR = Path('/kaggle/working/week5_predict_{task}_test_b2_seed43')
EXPECTED_ROWS = {count}
EXPECTED_INPUT_SHA256 = {info['input_sha256']!r}
if not MODEL_PATH.strip() or not INPUT_PATH.strip():
    raise ValueError('Bạn chưa điền MODEL_PATH và INPUT_PATH ở ô đầu notebook.')
MODEL_ZIP, INPUT_TSV = Path(MODEL_PATH), Path(INPUT_PATH)
if not MODEL_ZIP.exists():
    raise FileNotFoundError('MODEL_PATH không tồn tại.')
if not INPUT_TSV.is_file():
    raise FileNotFoundError('INPUT_PATH phải là file TSV test không gold.')
if hashlib.sha256(INPUT_TSV.read_bytes()).hexdigest() != EXPECTED_INPUT_SHA256:
    raise ValueError('Sai input: cần đúng TSV TEST tuần 5, không dùng TSV dev hoặc bundle khác.')
print('WEEK5_INPUT_PATHS_OK:', TASK, 'expected rows', EXPECTED_ROWS)
''')
        notebook['cells'][7] = code('''records_to_check = load_records(INPUT_TSV, TASK, labeled=False)
assert len(records_to_check) == EXPECTED_ROWS
assert all(all(v is None for v in r['labels'] + r['annotation_std']) for r in records_to_check)
frame, prediction_manifest = run_unlabeled_prediction(
    MODEL_ZIP, MODEL_PREFIX, INPUT_TSV, TASK, OUTPUT_DIR,
    expected_model='B2', expected_seed=43)
assert len(frame) == EXPECTED_ROWS
prediction_manifest.update(purpose='week5_unlabeled_test_rehearsal', test_metrics_computed=False)
(OUTPUT_DIR / 'PREDICT_MANIFEST.json').write_text(
    json.dumps(prediction_manifest, indent=2) + chr(10), encoding='utf-8')
# One small output ZIP, no model weights, raw contexts or gold.
from zipfile import ZipFile, ZIP_DEFLATED
zip_path = OUTPUT_DIR.with_suffix('.zip')
with ZipFile(zip_path, 'w', ZIP_DEFLATED) as z:
    for name in [f'en-{TASK}-pred.tsv', 'predictions.tsv', 'PREDICT_MANIFEST.json']:
        z.write(OUTPUT_DIR / name, name)
print('WEEK5_TEST_REHEARSAL_READY:', zip_path)
''')
        notebook['cells'][8]['source'] = ['## Tải output\n',
            'Save Version → kiểm Output. Tải ZIP week5_predict_*_test_b2_seed43.zip và giữ fixed-version URL.\n',
            'Không upload dữ liệu/weights lên Git. Không tính Spearman, RMSE hoặc bất kỳ metric test nào.\n']
        for i, cell in enumerate(notebook['cells']):
            cell['id'] = f'week5-{task}-{i}'
            if cell['cell_type'] == 'code':
                ast.parse(''.join(cell['source']))
                cell.update(outputs=[], execution_count=None)
        path = ROOT / f'scripts/week5/dat/{number}_PREDICT_{task.upper()}_TEST_B2_seed43.ipynb'
        path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
        print(task, 'prepared test rows', count, 'input bytes', target_path.stat().st_size, flush=True)
    (out / 'INPUT_MANIFEST.json').write_text(json.dumps(manifest_out, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
