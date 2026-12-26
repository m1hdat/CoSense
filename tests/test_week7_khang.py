"""Ô trung bình 3 seed trong PREDICT_kaggle.ipynb: chạy với model giả, không cần GPU."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HDR = 'ContextID\tCompound\tMod\tHead\tContext\tModAvg\tHeadAvg\tModStd\tHeadStd\n'


def ns_with_ensemble(tmp_path, preds):
    nb = json.loads((ROOT / 'notebooks/PREDICT_kaggle.ipynb').read_text(encoding='utf-8'))
    ns = dict(Path=Path, np=np, TASK='nn', INPUT_TSV=tmp_path / 'in.tsv')
    for i in (3, 4):
        exec(''.join(nb['cells'][i]['source']), ns)
    cell = next(''.join(c['source']) for c in nb['cells'] if ''.join(c['source']).startswith('# ===== Trung bình điểm'))
    exec(cell, ns)  # SEED_MODEL_PATHS trống -> chỉ định nghĩa hàm
    rows = [('1', 'ice cube', 'ice', 'cube', 'An ice cube.'), ('2', 'hot dog', 'hot', 'dog', 'A hot dog.'),
            ('3', 'ice cube', 'ice', 'cube', 'Ice cube again.')]
    (tmp_path / 'in.tsv').write_text(HDR.replace('\tModAvg\tHeadAvg\tModStd\tHeadStd', '') +
                                     ''.join('\t'.join(r) + '\n' for r in rows), encoding='utf-8')

    def fake(path, prefix, tsv, task, out, expected_model=None, expected_seed=None):
        recs = ns['load_records'](tsv, task, labeled=False)
        f = ns['prediction_frame'](recs, preds[expected_seed], expected_model, expected_seed, 'dev')
        f['fallback_reason'] = ''
        return f, {}
    ns['run_unlabeled_prediction'] = fake
    return ns


def test_mean_of_three_seeds_written_and_valid(tmp_path):
    preds = {42: [(1, 1), (2, 2), (3, 3)], 43: [(2, 2), (3, 3), (4, 4)], 44: [(3, 3), (4, 4), (5, 5)]}
    ns = ns_with_ensemble(tmp_path, preds)
    mean = ns['run_seed_ensemble']({s: 'x' for s in preds}, tmp_path / 'in.tsv', 'nn', tmp_path / 'out')
    assert mean['pred_ModAvg'].tolist() == [2, 3, 4]
    lines = (tmp_path / 'out/en-nn-pred.tsv').read_text().splitlines()
    assert [l.split('\t')[0] for l in lines] == ['1', '2', '3'] and lines[0].split('\t')[1:] == ['2', '2']


def test_id_order_mismatch_rejected(tmp_path):
    ns = ns_with_ensemble(tmp_path, {})
    a = pd.DataFrame({'context_id': ['1', '2'], 'pred_ModAvg': [1., 2.]})
    b = a.iloc[::-1].reset_index(drop=True)
    try:
        ns['average_predictions']([a, b])
    except ValueError:
        return
    raise AssertionError('should reject')
