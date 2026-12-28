"""Kiểm 4 run của Khang từ ZIP kết quả nhỏ và gộp bảng đủ 12 run.

Chạy từ gốc repo: python scripts/week8/khang/summarize_final_runs.py <thư mục đã giải nén>
"""
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).parent
WEEK8 = HERE.parent
KEYS = ['task', 'model', 'seed', 'split', 'output']


def canonical_sha(data):
    text = json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(',', ':'))
    return hashlib.sha256(text.encode()).hexdigest()


def audit_run(run, protocol):
    """Return per-output metric rows of one run; raise if anything differs from the locked recipe."""
    meta = json.loads((run / 'run_metadata.json').read_text(encoding='utf-8'))
    config = meta['config']
    family = {'nn': 'DeBERTaV3', 'pv': 'BERT'}[meta['task']]
    expected = dict(protocol['fixed_config'], seed=meta['seed'], **protocol['backbones'][family])
    expected['backbone'] = expected.pop('name')
    assert config == expected, f'{run.name}: config differs from recipe'
    rows = []
    for split in ('dev', 'test'):
        saved = json.loads((run / split / 'metrics.json').read_text(encoding='utf-8'))
        with zipfile.ZipFile(run / split / 'results_bundle.zip') as z:
            frame = pd.read_csv(io.BytesIO(z.read('predictions.tsv')), sep='\t', dtype={'context_id': str})
            manifest = json.loads(z.read('split_manifest.json'))
            assert json.loads(z.read('metrics.json')) == saved, f'{run.name}/{split}: metrics.json differs'
        assert canonical_sha(manifest) == protocol['reference_manifests'][meta['task']], f'{run.name}: manifest'
        assert frame.context_id.tolist() == manifest['partitions'][split], f'{run.name}/{split}: IDs'
        assert set(frame.split) == {split} and set(frame.seed) == {meta['seed']}
        for output, stored in saved['outputs'].items():
            gold, pred = frame[f'gold_{output}'].to_numpy(), frame[f'pred_{output}'].to_numpy()
            values = dict(spearman=spearmanr(gold, pred)[0], rmse=np.sqrt(np.mean((gold - pred) ** 2)),
                          mae=np.mean(np.abs(gold - pred)))
            assert np.isclose(values['spearman'], stored['spearman']['value'], atol=1e-9)
            assert np.isclose(values['rmse'], stored['rmse'], atol=1e-9)
            rows.append(dict(task=meta['task'], model=meta['model'], seed=meta['seed'], split=split,
                             output=output, rows=len(frame), **values))
    print(f"OK {run.name}: {meta['device']}, {meta['elapsed_seconds_this_invocation'] / 60:.2f} min, "
          f"best epoch {meta['best_epoch'] + 1}")
    return rows


def main(results_dir):
    protocol = json.loads((WEEK8 / 'cuong/protocol.json').read_text(encoding='utf-8'))
    runs = sorted(p for p in Path(results_dir).glob('*_full') if p.is_dir())
    assert len(runs) == 4, f'expected 4 runs, found {len(runs)}'
    khang = pd.DataFrame([row for run in runs for row in audit_run(run, protocol)])
    khang.to_csv(HERE / 'per_seed_metrics.csv', index=False)

    cuong = pd.read_csv(WEEK8 / 'cuong/per_seed_metrics.csv').rename(columns={'training_seed': 'seed'})
    dat = pd.read_csv(WEEK8 / 'dat/FINAL_RUN_METRICS.csv')
    columns = KEYS + ['spearman', 'rmse']
    table = pd.concat([cuong[columns], dat[columns], khang[columns]])
    table = table[table.model.isin(['B1', 'B2'])]
    assert not table.duplicated(KEYS).any(), 'duplicated run'
    assert len(table[['task', 'model', 'seed']].drop_duplicates()) == 12, 'not all 12 runs present'
    summary = table.groupby(['split', 'task', 'output', 'model'])[['spearman', 'rmse']].agg(['count', 'mean', 'std'])
    summary.columns = ['_'.join(c) for c in summary.columns]
    assert (summary.spearman_count == 3).all()
    summary.drop(columns='rmse_count').rename(columns={'spearman_count': 'seeds'}).to_csv(HERE / 'all_runs_summary.csv')
    print(summary.round(4).to_string())


if __name__ == '__main__':
    main(sys.argv[1])
