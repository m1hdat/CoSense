"""So trung bình 3 seed với từng seed trên dev bằng compare_systems. Chỉ đọc dev, không đọc internal test.

python -X utf8 scripts/week9/dat/compare_dev_ensemble.py --results <thư mục chứa {TAG}/dev/predictions.tsv>
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src'))
from compartment.data import SCHEMAS
from compartment.metrics import compare_systems

SYSTEMS = {'nn': 'NN_DeBERTaV3', 'pv': 'PV_BERT'}
SEEDS = (42, 43, 44)
ROWS = {'nn': 504, 'pv': 231}


def load_seeds(results, task, model='B2'):
    frames = {}
    for seed in SEEDS:
        tag = f'{SYSTEMS[task]}_{model}_seed{seed}_full'
        hits = [p for p in Path(results).rglob('predictions.tsv') if p.parent.name == 'dev' and p.parent.parent.name == tag]
        if len(hits) != 1:
            raise FileNotFoundError(f'Cần đúng 1 dev/predictions.tsv của {tag}, thấy {len(hits)}')
        f = pd.read_csv(hits[0], sep='\t', dtype={'context_id': str})
        if set(f['split']) != {'dev'} or set(f['seed']) != {seed} or len(f) != ROWS[task]:
            raise ValueError(f'{tag}: sai split, seed hoặc số dòng')
        frames[seed] = f
    return frames


def average(frames, task):
    frames = list(frames.values())
    if any(f['context_id'].tolist() != frames[0]['context_id'].tolist() for f in frames[1:]):
        raise ValueError('Thứ tự ID khác nhau giữa các seed')
    mean = frames[0].copy()
    for o in SCHEMAS[task]['labels']:
        mean['pred_' + o] = np.mean([f['pred_' + o].to_numpy(float) for f in frames], axis=0)
    return mean


def compare(job):
    results, task, seed, replicates = job
    frames = load_seeds(results, task)
    report = compare_systems(average(frames, task), frames[seed], task, replicates, 42)
    rows = []
    for output, metrics in report['outputs'].items():
        for metric in ('spearman', 'rmse'):
            m = metrics[metric]
            rows.append(dict(task=task, output=output, metric=metric, seed=seed, rows=report['rows'],
                             expressions=report['targets'], mean3=round(m['a'], 6), single=round(m['b'], 6),
                             gain=round(m['gain'], 6), ci_low=round(m['ci95'][0], 6), ci_high=round(m['ci95'][1], 6),
                             valid_draws=m['valid_replicates'], conclusion=m['conclusion']))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--replicates', type=int, default=10000)
    parser.add_argument('--output', type=Path, default=Path(__file__).with_name('DEV_ENSEMBLE_COMPARISON.csv'))
    args = parser.parse_args()
    jobs = [(args.results, task, seed, args.replicates) for task in SYSTEMS for seed in SEEDS]
    with ProcessPoolExecutor(4) as pool:
        rows = [row for part in pool.map(compare, jobs) for row in part]
    rows.sort(key=lambda r: (r['task'], r['output'], r['metric'], r['seed']))
    with args.output.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == '__main__':
    main()
