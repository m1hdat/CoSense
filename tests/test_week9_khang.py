import csv, json
from pathlib import Path
import types
nb = json.loads((Path(__file__).parents[1] / 'scripts/week9/khang/REHEARSAL_DATA_kaggle.ipynb').read_text(encoding='utf-8'))
rd = types.ModuleType('rd'); exec(''.join(nb['cells'][1]['source']), rd.__dict__)


def _w(path, rows):
    with open(path, 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, list(rows[0]), delimiter='\t', lineterminator='\n'); w.writeheader(); w.writerows(rows)


def test_make_and_score(tmp_path):
    n = 9
    for task, target, parts, labs in (('nn', 'Compound', ['Mod', 'Head'], ['ModAvg', 'HeadAvg', 'ModStd', 'HeadStd']),
                                      ('pv', 'ParticleVerb', ['Base', 'Particle'], ['Avg', 'Std'])):
        rows = [{'ContextID': str(i), target: f't{i}', **{p: 'x' for p in parts}, 'Context': 'c',
                 **{l: str(i * (1 + k)) for k, l in enumerate(labs)}} for i in range(n)]
        _w(tmp_path / f'en-{task}-train.tsv', rows)
        (tmp_path / f'split_manifest_{task}.json').write_text(json.dumps({'partitions': {
            'train': [str(i) for i in range(5)], 'dev': ['5', '6', '7'], 'test': ['8']}}))
    out = tmp_path / 'out'; rd.make(tmp_path, out)
    for task in ('nn', 'pv'):
        head = open(out / f'{task}_dev_unlabeled.tsv', encoding='utf-8').readline().split('\t')
        assert not set(head) & set(rd.LABELS[task] + rd.STD[task]) and 'Context' in head[-1] + ''.join(head)
        gold = list(csv.DictReader(open(out / f'{task}_dev_gold.tsv', encoding='utf-8'), delimiter='\t'))
        with open(tmp_path / 'pred.tsv', 'w', newline='') as f:  # dự đoán hoàn hảo -> rho=1, rmse=0
            w = csv.writer(f, delimiter='\t')
            for g in gold: w.writerow([g['ContextID'], *[g[l] for l in rd.LABELS[task]]])
        res = rd.score(task, out / f'{task}_dev_gold.tsv', tmp_path / 'pred.tsv')
        assert all(abs(v['spearman'] - 1) < 1e-9 and v['rmse'] < 1e-9 for v in res.values())
