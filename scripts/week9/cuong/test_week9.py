"""Meaningful dev pairing/slice guards and verbatim PREDICT reuse."""
import ast
import importlib.util
import json
import os
import subprocess
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from analyze_dev import average, check_raw, grouped_rows, masks, separation, thresholds

spec = importlib.util.spec_from_file_location('cuong_week9_notebook', HERE/'build_notebook.py')
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)


def fixture():
    contexts = ['alpha beta', 'alpha beta one two three four five six', 'no constituents here']
    records = [dict(context_id=str(i), target='alpha beta', task='nn', part1='alpha', part2='beta',
        context=c, labels=[float(i+1), float(i+2)], annotation_std=[None if i==2 else float(i), float(2-i)],
        alignment_status='missing' if i==2 else 'exact', spans=None if i==2 else [[0, 5], [6, 10]])
        for i, c in enumerate(contexts)]
    base = pd.DataFrame([dict(context_id=r['context_id'], target=r['target'], context=r['context'],
        part1=r['part1'], part2=r['part2'], task='nn', model='B1', split='dev', seed=42,
        alignment_status=r['alignment_status'], spans=json.dumps(r['spans']), truncated=False,
        fallback_reason=np.nan if r['spans'] else 'missing',
        gold_ModAvg=r['labels'][0], gold_HeadAvg=r['labels'][1],
        pred_ModAvg=r['labels'][0]+.1, pred_HeadAvg=r['labels'][1]-.2,
        annotation_std_ModAvg=r['annotation_std'][0], annotation_std_HeadAvg=r['annotation_std'][1]) for r in records])
    return records, {s: base.assign(seed=s, pred_ModAvg=base.pred_ModAvg+(s-42)*.1) for s in (42, 43, 44)}


@pytest.mark.parametrize('problem', ['missing_seed', 'duplicate_id', 'reordered_ids', 'gold', 'context', 'fallback', 'seed_slot'])
def test_ensemble_rejects_unpaired_or_misattributed_sources(problem):
    _, frames = fixture()
    if problem=='missing_seed': frames.pop(44)
    elif problem=='duplicate_id': frames[44].loc[1, 'context_id']='0'
    elif problem=='reordered_ids': frames[44]=frames[44].iloc[::-1]
    elif problem=='gold': frames[44].loc[0, 'gold_ModAvg']+=.1
    elif problem=='context': frames[44].loc[0, 'context']='other text'
    elif problem=='fallback': frames[44].loc[0, 'fallback_reason']='missing'
    elif problem=='seed_slot': frames[44]['seed']=43
    with pytest.raises(ValueError): average(frames, 'nn')


def test_mean_and_slice_partitions_keep_empty_and_missing_groups():
    records, frames = fixture()
    mean = average(frames, 'nn')
    np.testing.assert_allclose(mean.pred_ModAvg, frames[43].pred_ModAvg)
    assert thresholds(records, 'nn')['ModAvg']==.75
    groups = masks(mean, records, 'nn', 'ModAvg', .75)
    short = next(m for axis, level, m in groups if (axis, level)==('words_lt8', 'yes'))
    assert short.tolist()==[True, False, True]  # Exactly8 whitespace words is outside the short group.
    rows, _ = grouped_rows(mean, records, records, 'nn')
    assert next(r for r in rows if r['output']=='ModAvg' and r['level']=='missing')['rows']==1
    train = [dict(r, annotation_std=[3., 3.]) for r in records]
    empty, _ = grouped_rows(mean, records, train, 'nn')
    high = next(r for r in empty if r['output']=='ModAvg' and r['level']=='high')
    assert high['rows']==0 and high['spearman'] is None and high['mae'] is None


@pytest.mark.parametrize('text,spans,expected', [
    ('take off', [[0, 4], [5, 8]], 'adjacent'),
    ('take it off', [[0, 4], [8, 11]], 'separated'),
    ('take--off', [[0, 4], [6, 9]], 'adjacent'),
    ('take it off again', None, 'unresolved'),
])
def test_pv_separation_uses_resolved_spans(text, spans, expected):
    assert separation(dict(context=text, spans=spans))==expected


@pytest.mark.parametrize('field', ['context', 'annotation_std_ModAvg', 'context_id'])
def test_raw_source_link_rejects_text_std_and_id_changes(field):
    records, frames = fixture()
    check_raw(frames[42], records, 'nn')
    frames[42].loc[0, field] = 'changed' if field!='annotation_std_ModAvg' else 99.
    with pytest.raises(ValueError): check_raw(frames[42], records, 'nn')


def test_notebook_reuses_merged_helpers_and_only_changes_own_configuration():
    nb = builder.build()
    assert json.loads((HERE/'NN_B1_DEV_kaggle.ipynb').read_text(encoding='utf-8')) == nb
    base = json.loads((HERE.parents[2]/'notebooks/PREDICT_kaggle.ipynb').read_text(encoding='utf-8'))
    for got, original in zip(nb['cells'][5:10], base['cells'][4:9]):
        assert got['source']==original['source']
    config = ''.join(nb['cells'][4]['source'])
    assert "ENSEMBLE_MODEL = 'B1'" in config and "'pv': ''" in config
    for cell in nb['cells']:
        if cell['cell_type']=='code':
            ast.parse(''.join(cell['source']))
            assert cell['outputs']==[] and cell['execution_count'] is None
    assert "['ContextID', 'Compound', 'Mod', 'Head', 'Context']" in ''.join(nb['cells'][3]['source'])


def test_builder_cli_handles_vietnamese_source_under_ascii_locale(tmp_path):
    output = tmp_path/'nn_b1.ipynb'
    env = dict(os.environ, LC_ALL='C', LANG='C', PYTHONUTF8='0', PYTHONCOERCECLOCALE='0',
               PYTHONDONTWRITEBYTECODE='1')
    result = subprocess.run([sys.executable, str(HERE/'build_notebook.py'), '--output', str(output)],
                            env=env, capture_output=True)
    assert result.returncode == 0, result.stderr.decode('utf-8', errors='replace')
    notebook = json.loads(output.read_text(encoding='utf-8'))
    assert 'Tuần9' in ''.join(notebook['cells'][0]['source'])
