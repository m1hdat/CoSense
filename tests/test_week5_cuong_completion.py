"""Completion checks must use manifest train labels and exact frozen dev coverage."""
import hashlib
import importlib.util
import json
from pathlib import Path
import zipfile

import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location('complete_week5',
    Path(__file__).resolve().parents[1]/'scripts/week5/cuong/complete_comparisons.py')
completion = importlib.util.module_from_spec(spec)
spec.loader.exec_module(completion)


def fixture_files(tmp_path, *, overlap=False, missing_train=False, wrong_hash=False, model='B2'):
    # A nonnumeric holdout label proves B0 never parses held-out labels.
    raw = ('ContextID\tAvg\ntrain0\t0.5\ntrain1\t1.5\n'
           '0\t0\n1\t2\n2\t4\ntest0\tDO_NOT_PARSE\n').encode()
    if missing_train:
        raw = raw.replace(b'train1\t1.5\n', b'')
    manifest = dict(task='pv', partitions=dict(train=['train0', 'train1'],
        dev=['0', '1', '2'], test=['0' if overlap else 'test0']),
        source_sha256='invalid' if wrong_hash else hashlib.sha256(raw).hexdigest())
    frame = pd.DataFrame(dict(context_id=['0', '1', '2'], task='pv', target='expression',
        split='dev', seed=43, model=model, gold_Avg=[0., 2., 4.], pred_Avg=[.1, 2.2, 3.9]))
    source = tmp_path/'results.zip'
    with zipfile.ZipFile(source, 'w') as archive:
        archive.writestr('run_metadata.json', json.dumps(dict(task='pv', model=model, seed=43,
            config={'smoke': False}, output_order=['Avg'])))
        archive.writestr('split_manifest.json', json.dumps(manifest))
        archive.writestr('metrics.json', '{}')
        for name in ['predictions.tsv', 'error_analysis.tsv']:
            archive.writestr(name, frame.to_csv(sep='\t', index=False))
    data_zip = tmp_path/'data.zip'
    with zipfile.ZipFile(data_zip, 'w') as archive:
        archive.writestr('en-pv-train.tsv', raw)
    return source, data_zip


def test_b0_uses_only_train_labels_and_preserves_dev_identity(tmp_path):
    source, data = fixture_files(tmp_path)
    _, actual, baseline, evidence = completion.train_mean_baseline(source, data)
    assert baseline.pred_Avg.tolist() == [1., 1., 1.]
    assert baseline.model.tolist() == ['B0'] * 3
    assert baseline.context_id.equals(actual.context_id)
    assert baseline.gold_Avg.equals(actual.gold_Avg)
    assert evidence['train_rows'] == 2
    assert evidence['fitted_on_dev_or_test'] is False


@pytest.mark.parametrize('problem, expected', [
    ('overlap', 'overlap'), ('missing_train', 'Missing manifest train IDs'),
    ('wrong_hash', 'does not match run manifest')])
def test_b0_rejects_unverified_data_or_partitions(tmp_path, problem, expected):
    source, data = fixture_files(tmp_path, **{problem: True})
    with pytest.raises(ValueError, match=expected):
        completion.train_mean_baseline(source, data)


def test_b0_rejects_wrong_source_model(tmp_path):
    source, data = fixture_files(tmp_path, model='B1')
    with pytest.raises(ValueError, match='Expected B2'):
        completion.train_mean_baseline(source, data)


def test_parity_gate_does_not_count_other_seeds_as_pv42(tmp_path):
    source, _ = fixture_files(tmp_path)
    with pytest.raises(ValueError, match='real PV B2/B1 seed42'):
        completion.legacy_parity(source, source, 5, 42)
