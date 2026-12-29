"""Dev: trung bình B1+B2 (6 bộ dự đoán, trọng số đều) so với trung bình 3 seed B2. Không đọc internal test.

.venv/Scripts/python -X utf8 scripts/week9/khang/compare_b1b2.py
"""
from pathlib import Path
import sys
import zipfile

import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src'))
from compartment.data import SCHEMAS
from compartment.metrics import compare_systems


def load(task, model, seed):
    path = ROOT / f'results/{task}/{model}_seed{seed}/{task.upper()}_{model}_seed{seed}_full_results.zip'
    with zipfile.ZipFile(path) as z:
        f = pd.read_csv(z.open('predictions.tsv'), sep='\t', dtype={'context_id': str})
    assert set(f['split']) == {'dev'} and set(f['seed']) == {seed}, path
    return f


def average(frames, task):
    assert all(f['context_id'].tolist() == frames[0]['context_id'].tolist() for f in frames), 'lệch thứ tự ID'
    mean = frames[0].copy()
    for o in SCHEMAS[task]['labels']:
        mean['pred_' + o] = sum(f['pred_' + o] for f in frames) / len(frames)
    return mean


for task in ('nn', 'pv'):
    frames = {m: [load(task, m, s) for s in (42, 43, 44)] for m in ('B1', 'B2')}
    for o in SCHEMAS[task]['labels']:  # in điểm từng seed để đối chiếu plan/candidates.md
        for m, fs in frames.items():
            print(task, o, m, 'từng seed:', [round(spearmanr(f['gold_' + o], f['pred_' + o])[0], 4) for f in fs])
    report = compare_systems(average(frames['B1'] + frames['B2'], task), average(frames['B2'], task), task, 10000, 42)
    for output, metrics in report['outputs'].items():
        for name in ('spearman', 'rmse'):
            r = metrics[name]
            print(f"{task} {output} {name}: B1+B2 {r['a']:.4f} | B2 {r['b']:.4f} | gain {r['gain']:+.4f} "
                  f"CI95 [{r['ci95'][0]:+.4f}; {r['ci95'][1]:+.4f}] {r['conclusion']}")
