"""Development-only week7 tables preserve pairing and deterministic B0 semantics."""
import copy
import csv
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import zipfile

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts/week7/cuong'))
import build_dev_tables as tables
from fetch_dev_sources import fetch_slot
from compare_backbones import inspect_bundle

SPEC = importlib.util.spec_from_file_location('week6_fixtures', ROOT/'tests/test_week6_cuong.py')
fixtures = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fixtures)


@pytest.fixture(scope='module')
def dev_inputs(tmp_path_factory):
    directory = tmp_path_factory.mktemp('week7_synthetic')
    raw = io.StringIO()
    writer = csv.writer(raw, delimiter='\t', lineterminator='\n')
    writer.writerow(['ContextID', 'ModAvg', 'HeadAvg'])
    for i in range(fixtures.POLICY['partitions']['nn']['train']):
        writer.writerow([f'train-{i}', 2, 2])
    # Non-training labels must not affect the B0 value.
    writer.writerow(['dev-0', 5, 5]); writer.writerow(['test-0', 0, 0])
    raw_bytes = raw.getvalue().encode()
    data = directory/'raw.zip'
    with zipfile.ZipFile(data, 'w') as archive:
        archive.writestr('en-nn-train.tsv', raw_bytes)
    policy = json.loads((ROOT/'scripts/week7/cuong/protocol.json').read_text())
    policy['chosen_backbones'] = {'nn': 'BERT'}
    policy['bootstrap']['replicates'] = 10
    runs = []
    for model in ['B1', 'B2']:
        for seed in [42, 43, 44]:
            def change(meta, manifest, metrics, history):
                meta['model'] = model
                manifest['source_sha256'] = hashlib.sha256(raw_bytes).hexdigest()
            path = fixtures.bundle(directory/f'{model}_{seed}.zip', seed=seed, mutation=change)
            runs.append(dict(task='nn', model=model, family='BERT', seed=seed, path=path.name))
    with zipfile.ZipFile(directory/'B2_42.zip') as archive:
        policy['reference_manifests']['nn'] = hashlib.sha256(archive.read('split_manifest.json')).hexdigest()
    inputs = dict(reference_bundles={'nn': 'B2_42.zip'}, runs=runs)
    path = directory/'inputs.json';path.write_text(json.dumps(inputs))
    policy_path = directory/'policy.json';policy_path.write_text(json.dumps(policy))
    return directory, path, policy_path, inputs, policy, data


def test_b1_validator_is_explicit_and_week6_default_stays_b2(dev_inputs):
    directory, _, _, _, policy, _ = dev_inputs
    with pytest.raises(ValueError, match='only B2'):
        inspect_bundle(directory/'B1_42.zip', policy)
    assert inspect_bundle(directory/'B1_42.zip', policy, expected_model='B1')['meta']['model'] == 'B1'


@pytest.mark.parametrize('problem, match', [('missing', 'Incomplete'), ('duplicate', 'Duplicate'), ('backbone', 'Wrong selected')])
def test_catalog_cannot_mix_or_silently_drop_slots(dev_inputs, problem, match):
    directory, _, _, original, policy, _ = dev_inputs
    inputs = copy.deepcopy(original)
    if problem == 'missing':
        inputs['runs'].pop()
    elif problem == 'duplicate':
        inputs['runs'].append(inputs['runs'][0])
    else:
        inputs['runs'][0]['family'] = 'DeBERTaV3'
    path = directory/f'{problem}.json';path.write_text(json.dumps(inputs))
    with pytest.raises(ValueError, match=match):
        tables.read_catalog(path, policy)


def test_sample_sd_and_b0_undefined_correlation_are_not_conflated():
    rows = []
    for model, seeds in [('B0', [None]), ('B1', [42, 43, 44])]:
        for i, seed in enumerate(seeds):
            row = dict(task='pv', split='dev', backbone='BERT', model=model, training_seed=seed,
                       output='Avg', rows=5, targets=2)
            row.update({m: float(i+1) for m in tables.METRICS})
            if model == 'B0':row['spearman'] = None
            rows.append(row)
    b0, b1 = tables.summarize(rows)
    assert b0['spearman_mean'] is None and b0['spearman_sd'] is None
    assert b0['rmse_sd'] is None and b0['fitted_seed_count'] == 0
    assert b1['rmse_mean'] == 2 and b1['rmse_sd'] == 1  # sample, not population SD
    with pytest.raises(ValueError, match='three fitted'):
        tables.summarize(rows[:-1])


def test_dev_cli_uses_train_only_b0_and_never_certifies_final_runs(dev_inputs, tmp_path):
    _, inputs, protocol, _, _, raw = dev_inputs
    out = tmp_path/'analysis'
    subprocess.run([sys.executable, str(ROOT/'scripts/week7/cuong/build_dev_tables.py'),
        '--inputs', str(inputs), '--protocol', str(protocol), '--data-zip', str(raw),
        '--output', str(out), '--report', str(tmp_path/'report.md'),
        '--paper-table', str(tmp_path/'table.tex'), '--workers', '1'], check=True)
    status = json.loads((out/'STATUS.json').read_text())
    assert status['source_count'] == 6 and status['b0']['nn']['train_means'] == {'ModAvg': 2., 'HeadAvg': 2.}
    assert not status['internal_test_used'] and not status['final_recipe_merged']
    assert status['final_runs_verified'] == 0
    rows = list(csv.DictReader((out/'summary_metrics.csv').open()))
    assert len(rows) == 6
    assert all(r['spearman_mean'] == '' and r['rmse_sd'] == '' for r in rows if r['model']=='B0')
    assert (out/'PROTOCOL.json').read_bytes() == protocol.read_bytes()
    caption = (tmp_path/'table.tex').read_text()
    assert 'NN504' in caption and 'NN uses BERT' in caption and 'PV231' not in caption
    assert 'NN dev504 (BERT)' in (tmp_path/'report.md').read_text()


def test_development_cli_refuses_test_scope_without_reading_inputs(tmp_path):
    policy = json.loads((ROOT/'scripts/week7/cuong/protocol.json').read_text())
    policy['evaluation_split'] = 'test'
    protocol = tmp_path/'policy.json';protocol.write_text(json.dumps(policy))
    out = tmp_path/'forbidden'
    result = subprocess.run([sys.executable, str(ROOT/'scripts/week7/cuong/build_dev_tables.py'),
        '--protocol', str(protocol), '--inputs', str(tmp_path/'missing.json'),
        '--data-zip', str(tmp_path/'missing.zip'), '--output', str(out)], capture_output=True, text=True)
    assert result.returncode == 2 and 'internal test stays closed' in result.stderr
    assert not out.exists()


def test_b1_fetch_preserves_model_identity_and_uses_cached_members(dev_inputs, tmp_path):
    directory, _, _, _, policy, _ = dev_inputs
    model, tag = 'B1', 'NN_BERT_B1_seed42_full'
    cache = tmp_path/'cache'
    ref = policy['datasets']['nn'][model]['ref']
    root = cache/ref.replace('/', '__')/'v1'/tag
    root.mkdir(parents=True)
    with zipfile.ZipFile(directory/'B1_42.zip') as archive:
        members = {n: archive.read(n) for n in archive.namelist()}
    members.update({'target_statistics.tsv': b'', 'error_groups.tsv': b''})
    inventory = []
    for name, data in members.items():
        path = root/'dev'/name;path.parent.mkdir(parents=True, exist_ok=True);path.write_bytes(data)
        inventory.append(dict(name='dev/'+name, bytes=len(data), sha256=hashlib.sha256(data).hexdigest()))
    (root/'CONTENTS.json').write_text(json.dumps(dict(identity=dict(task='nn', model='B1', family='BERT', seed=42),files=inventory)))
    result = fetch_slot('nn', 'B1', 42, policy, tmp_path/'output', [cache])
    assert result['model'] == 'B1' and result['tag'] == tag
    assert result['small_members_match_inventory'] and not result['model_weights_downloaded']


def summary_fixture():
    row = dict(task='pv', split='dev', backbone='RoBERTa', model='B1',
               output='Avg', rows=123, targets=9, fitted_seed_count=3)
    for metric in tables.METRICS:
        row[metric+'_mean'], row[metric+'_sd'] = .5, .1
    return row


def test_paper_caption_uses_observed_task_backbone_and_rows():
    caption = tables.paper_table([summary_fixture()])
    assert 'PV123' in caption and 'PV uses RoBERTa' in caption
    assert 'NN504' not in caption and 'DeBERTa' not in caption and 'PV231' not in caption


def test_report_metadata_must_agree_with_protocol():
    row = summary_fixture()
    policy = dict(chosen_backbones={'pv': 'RoBERTa'}, partitions={'pv': {'dev': 123}},
                  training_seeds=[42, 43, 44], bootstrap=dict(replicates=10, seed=42))
    report = tables.report_text([row], {}, policy)
    assert 'PV dev123 (RoBERTa)' in report and 'NN504' not in report
    policy['partitions']['pv']['dev'] = 231
    with pytest.raises(ValueError, match='differs from protocol'):
        tables.report_text([row], {}, policy)


@pytest.mark.parametrize('field, value', [('split', 'test'), ('backbone', 'BERT'), ('rows', 124), ('targets', 10)])
def test_paper_cannot_hide_inconsistent_summary_metadata(field, value):
    a = summary_fixture(); b = dict(a, model='B2'); b[field] = value
    with pytest.raises(ValueError, match='Contradictory'):
        tables.paper_table([a, b])


@pytest.mark.parametrize('field, value', [('split', 'test'), ('backbone', 'RoBERTa'), ('rows', 6), ('targets', 3)])
def test_seed_summary_cannot_mix_cohorts(field, value):
    rows = [dict(task='pv', split='dev', backbone='BERT', model='B1', training_seed=seed,
                 output='Avg', rows=5, targets=2, **{m: .5 for m in tables.METRICS}) for seed in [42, 43, 44]]
    rows[1][field] = value
    with pytest.raises(ValueError, match='mixed '+field):
        tables.summarize(rows)
