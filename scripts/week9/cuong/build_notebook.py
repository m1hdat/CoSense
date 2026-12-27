"""Configure the merged PREDICT notebook for NN B1 dev; no new inference module."""
import argparse
import ast
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
TARGET = HERE/'NN_B1_DEV_kaggle.ipynb'

PREPARE = '''# Frozen dev only; inference input has no gold/Std.
import csv, hashlib
WORK = Path(os.environ.get('COSENSE_WEEK9_WORK', '/kaggle/working/week9_cuong'))
DATA_ROOT = os.environ.get('COSENSE_WEEK9_DATA', '/kaggle/input')
folder = locate_frozen_task(DATA_ROOT, 'nn', WORK / 'data')
manifest = json.loads((folder / 'split_manifest_nn.json').read_text(encoding='utf-8-sig'))
identity = hashlib.sha256(json.dumps(manifest, sort_keys=True, ensure_ascii=False,
                                   separators=(',', ':')).encode()).hexdigest()
if identity != EXPECTED_MANIFEST:
    raise ValueError('NN frozen manifest differs from approved recipe')
raw = folder / 'en-nn-train.tsv'
if hashlib.sha256(raw.read_bytes()).hexdigest() != manifest['source_sha256']:
    raise ValueError('NN raw source differs from frozen manifest')
dev_ids = manifest['partitions']['dev']
with raw.open(encoding='utf-8-sig', newline='') as stream:
    reader = csv.DictReader(stream, delimiter='\\t')
    fields = reader.fieldnames
    rows = [r for r in reader if r['ContextID'] in set(dev_ids)]
if len(rows) != 504 or [r['ContextID'] for r in rows] != dev_ids:
    raise ValueError('Expected exactly504 frozen dev rows in source order')
INPUT_DIR = WORK / 'input'
INPUT_DIR.mkdir(parents=True, exist_ok=True)
DEV_INPUT = INPUT_DIR / 'nn_dev_unlabeled.tsv'
DEV_GOLD = INPUT_DIR / 'nn_dev_gold.tsv'
for path, names in [(DEV_INPUT, ['ContextID', 'Compound', 'Mod', 'Head', 'Context']), (DEV_GOLD, fields)]:
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, names, delimiter='\\t', lineterminator='\\n', extrasaction='ignore')
        writer.writeheader(); writer.writerows(rows)
print('DEV_INPUT_READY:', len(rows), 'rows; gold kept separate')
'''

FINISH = '''# Verify actual checkpoint inference, dev score parity and submission.
summary = dict(task='nn', model='B1', seeds=list(SEEDS), rows=504, internal_test_evaluated=False,
               gpu=torch.cuda.is_available(), device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
               checkpoint_source='minhdat27/nn-b1-output version1 grid; final42/43 weights/tokenizer/encoder matched27-12, equivalent config',
               runs={}, dev_metrics={})
manifest = json.loads((OUTPUT_ROOT / 'nn/ENSEMBLE_MANIFEST.json').read_text(encoding='utf-8'))
for seed in SEEDS:
    path = OUTPUT_ROOT / 'nn' / f'seed{seed}' / 'predictions.tsv'
    frame = pd.read_csv(path, sep='\\t', dtype={'context_id': str})
    if frame.context_id.tolist() != ensembles['nn'].context_id.tolist():
        raise ValueError('Replay ID order differs')
    frame['target'] = ensembles['nn']['target'].to_numpy()
    observed = evaluate(with_gold(frame, str(DEV_GOLD), 'nn'), 'nn')[0]['outputs']
    metric_rows = {}
    for output in SCHEMAS['nn']['labels']:
        actual = dict(spearman=observed[output]['spearman']['value'], rmse=observed[output]['rmse'])
        expected = EXPECTED_METRICS[str(seed)][output]
        if any(format(actual[k], '.4f') != format(expected[k], '.4f') for k in actual):
            raise ValueError(f'Dev metrics differ at4 decimals: seed{seed}/{output}')
        metric_rows[output] = actual
    if manifest['fallback_rows'][str(seed)] != 0:
        raise ValueError('NN B1 fallback count differs from training reference')
    reference_path = Path(SEED_MODELS['nn'][seed]) / 'dev/predictions.tsv'
    if not reference_path.is_file():
        raise ValueError('Missing dev reference in source checkpoint directory')
    reference = pd.read_csv(reference_path, sep='\\t', dtype={'context_id': str})
    if reference.context_id.tolist() != frame.context_id.tolist():
        raise ValueError('Training reference ID/order differs')
    cols = ['pred_' + o for o in SCHEMAS['nn']['labels']]
    gap = float(np.max(np.abs(frame[cols].to_numpy()-reference[cols].to_numpy())))
    if gap >5e-5:
        raise ValueError('Checkpoint predictions differ by more than5e-5')
    summary['runs'][str(seed)] = dict(seconds=manifest['seed_runs'][str(seed)]['elapsed_seconds'],
        fallback_rows=0, metric_matches_four_decimals=True, max_prediction_difference=gap,
        predictions_round4_identical=bool(np.array_equal(frame[cols].to_numpy().round(4), reference[cols].to_numpy().round(4))))
    summary['dev_metrics'][str(seed)] = metric_rows
scored = evaluate(with_gold(ensembles['nn'], str(DEV_GOLD), 'nn'), 'nn')[0]['outputs']
summary['dev_metrics']['mean3'] = {o: dict(spearman=v['spearman']['value'], rmse=v['rmse']) for o, v in scored.items()}
summary['submission_valid'] = bool(validate_submission(OUTPUT_ROOT / 'nn/en-nn-pred.tsv', dev_ids, 'nn'))
summary['packages'] = {n: importlib.metadata.version(n) for n in ['torch', 'transformers', 'tokenizers', 'numpy', 'pandas', 'scipy']}
dump(OUTPUT_ROOT / 'WEEK9_SUMMARY.json', summary)
import zipfile
result = WORK / 'week9_cuong_results.zip'
with zipfile.ZipFile(result, 'w', zipfile.ZIP_DEFLATED) as archive:
    for p in sorted(OUTPUT_ROOT.rglob('*')):
        if p.is_file(): archive.write(p, p.relative_to(OUTPUT_ROOT).as_posix())
print('WEEK9_CUONG_DONE:', result, json.dumps(summary, ensure_ascii=False))
'''


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError('Upstream configuration changed: '+old)
    return text.replace(old, new)


def build():
    nb = json.loads((ROOT/'notebooks/PREDICT_kaggle.ipynb').read_text(encoding='utf-8'))
    cells = [''.join(c['source']) for c in nb['cells']]
    policy = json.loads((ROOT/'scripts/week8/cuong/protocol.json').read_text(encoding='utf-8'))
    expected = {}
    with (HERE/'dev_metrics.csv').open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            if row['task'] == 'nn' and row['model'] == 'B1' and row['system'] != 'mean3':
                expected.setdefault(row['system'], {})[row['output']] = {k: float(row[k]) for k in ('spearman', 'rmse')}
    if set(expected) != {'42', '43', '44'} or any(set(v) != {'ModAvg', 'HeadAvg'} for v in expected.values()):
        raise ValueError('Need all three verified NN B1 dev references before building')
    prepare = f"EXPECTED_MANIFEST = {policy['reference_manifests']['nn']!r}\nEXPECTED_METRICS = {expected!r}\n"+PREPARE
    config = replace_once(cells[1], 'INPUT_PATHS = {\'nn\': r"", \'pv\': r""}', "INPUT_PATHS = {'nn': str(DEV_INPUT), 'pv': ''}")
    config = replace_once(config, 'DEV_LABELED_PATHS = {\'nn\': r"", \'pv\': r""}', "DEV_LABELED_PATHS = {'nn': str(DEV_GOLD), 'pv': ''}")
    config = replace_once(config, "ENSEMBLE_MODEL = 'B2'", "ENSEMBLE_MODEL = 'B1'")
    config = replace_once(config, "MODEL_ROOT = Path('/kaggle/input')", "MODEL_ROOT = Path(os.environ.get('COSENSE_WEEK9_MODELS', '/kaggle/input'))")
    config = replace_once(config, "OUTPUT_ROOT = Path('/kaggle/working/ensemble')", "OUTPUT_ROOT = WORK / 'ensemble'")
    intro = ('# Tuần9 — Cương: NN B1,3 seed, chỉ dev\n\n'
        'Add Input `minhdat27/cosense-data` và `minhdat27/nn-b1-output` version1. GPU T4 hoặc CPU; Internet cho setup nếu thiếu thư viện. '
        'Save Version → Save & Run All; gửi `week9_cuong_results.zip` và saved-version URL. Không train hoặc chấm test.\n\n'
        'Dùng nguyên model/inference/ensemble helpers của PREDICT đã merge. Nguồn weights là grid Đạt; đối chiếu complete ZIP27/12 xác nhận weights/tokenizer/encoder42/43 trùng final Cương, config tương đương. '
        'Bản local hỗ trợ `COSENSE_WEEK9_DATA`, `COSENSE_WEEK9_MODELS`, `COSENSE_WEEK9_WORK`.\n')
    order = [('markdown', intro), ('code', cells[2]), ('code', cells[3]), ('code', prepare), ('code', config)]
    order += [('code', s) for s in cells[4:9]]+[('code', FINISH)]
    nb['cells'] = []
    for i, (kind, source) in enumerate(order):
        c = dict(cell_type=kind, id=f'week9-cuong-{i}', metadata={}, source=source.splitlines(keepends=True))
        if kind == 'code':
            ast.parse(source)
            c.update(execution_count=None, outputs=[])
        nb['cells'].append(c)
    nb['metadata'].pop('cosense', None)
    return nb


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=TARGET)
    parser.add_argument('--run', action='store_true', help='Execute this same source locally; models/data paths from environment')
    args = parser.parse_args()
    notebook = build()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(notebook, ensure_ascii=False, indent=1)+'\n', encoding='utf-8', newline='\n')
    print('NOTEBOOK_READY:', args.output, flush=True)
    if args.run:
        ns = dict(__name__='__main__')
        for i, cell in enumerate(notebook['cells']):
            if cell['cell_type'] == 'code':
                print('RUN_CELL:', i, flush=True)
                exec(compile(''.join(cell['source']), f'NN_B1_DEV:cell{i}', 'exec'), ns)
