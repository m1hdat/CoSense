"""Week6 acceptance and input gates; synthetic rows never enter reports."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import zipfile

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('week6_backbones', ROOT/'scripts/week6/cuong/compare_backbones.py')
week6 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(week6)
POLICY = json.loads((ROOT/'scripts/week6/cuong/protocol.json').read_text())


def bundle(path, *, seed=42, mutation=None):
    ids = {name: [f'{name}-{i}' for i in range(count)]
           for name, count in POLICY['partitions']['nn'].items()}
    rows = len(ids['dev'])
    frame = pd.DataFrame(dict(context_id=ids['dev'], target=[f'word-{i//2}' for i in range(rows)],
                              task='nn', split='dev', model='B2', seed=seed))
    for output in ['ModAvg', 'HeadAvg']:
        frame['gold_'+output] = [i % 5 + .1 for i in range(rows)]
        frame['pred_'+output] = frame['gold_'+output] + .2
    config = dict(POLICY['fixed_config'], seed=seed, backbone='bert-base-uncased',
                  revision=POLICY['backbones']['BERT']['revision'])
    meta = dict(task='nn', model='B2', seed=seed, config=config, best_epoch=1,
                actual_split_ids={k: v[:] for k, v in ids.items() if k != 'test'},
                output_order=['ModAvg', 'HeadAvg'])
    manifest = dict(task='nn', partitions=ids)
    metrics = week6.evaluate(frame, 'nn')[0]
    history = pd.DataFrame(dict(epoch=[0, 1], dev_spearman=[.5, 1.], dev_rmse=[.1, .2]))
    if mutation:
        mutation(meta, manifest, metrics, history)
    frame['model'] = meta['model']
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as archive:
        for name, value in [('run_metadata', meta), ('split_manifest', manifest), ('metrics', metrics)]:
            archive.writestr(name+'.json', json.dumps(value))
        archive.writestr('predictions.tsv', frame.to_csv(sep='\t', index=False))
        archive.writestr('error_analysis.tsv', '')
        archive.writestr('training_history.csv', history.to_csv(index=False))
    return path


def test_reference_accepts_new_seed_but_not_different_manifest(tmp_path):
    ref = week6.inspect_bundle(bundle(tmp_path/'ref.zip'), POLICY)
    week6.inspect_bundle(bundle(tmp_path/'seed43.zip', seed=43), POLICY, reference=ref)
    def change(meta, manifest, metrics, history):
        manifest['partitions']['test'][0] = 'different-heldout-id'
    with pytest.raises(ValueError, match='Full manifest differs'):
        week6.inspect_bundle(bundle(tmp_path/'other.zip', mutation=change), POLICY, reference=ref)


@pytest.mark.parametrize('problem, message', [
    ('other_split', 'Wrong split'), ('smoke', 'Fixed config'), ('revision', 'revision'),
    ('B1', 'only B2'), ('RMSE_selection', 'not selected by dev Spearman'),
    ('metric', 'recomputation differs'), ('train_coverage', 'order/coverage')])
def test_rejects_incompatible_or_unverified_runs(tmp_path, problem, message):
    def change(meta, manifest, metrics, history):
        if problem == 'other_split':
            manifest['partitions']['dev'].append('another-dev-id')
        elif problem == 'smoke':
            meta['config']['smoke'] = True
        elif problem == 'revision':
            meta['config']['revision'] = 'wrong-version'
        elif problem == 'B1':
            meta['model'] = 'B1'
        elif problem == 'RMSE_selection':
            meta['best_epoch'] = 0
        elif problem == 'metric':
            metrics['outputs']['ModAvg']['rmse'] += .01
        else:
            meta['actual_split_ids']['train'].pop()
    with pytest.raises(ValueError, match=message):
        week6.inspect_bundle(bundle(tmp_path/'bad.zip', mutation=change), POLICY)


def test_older_results_can_recompute_optional_metrics(tmp_path):
    def change(meta, manifest, metrics, history):
        del metrics['outputs']['ModAvg']['mae']
    run = week6.inspect_bundle(bundle(tmp_path/'old.zip', mutation=change), POLICY)
    assert run['source']['recomputed_missing_published_metrics'] == ['ModAvg/mae']


@pytest.mark.parametrize('metric', ['spearman', 'rmse'])
def test_export_must_match_selected_epoch_not_just_its_own_metrics(tmp_path, metric):
    def change(meta, manifest, metrics, history):
        # Still the maximum-Spearman epoch; exported predictions and their
        # published metrics remain consistent with each other.
        history.loc[1, 'dev_'+metric] = .9 if metric == 'spearman' else .21
    with pytest.raises(ValueError, match='differs from selected checkpoint history'):
        week6.inspect_bundle(bundle(tmp_path/'stale_export.zip', mutation=change), POLICY)


def evidence():
    values = dict(spearman=dict(a=.7, gain=.1, ci95=[.02, .18], valid_replicates=10000, invalid_replicates=0),
                  rmse=dict(ci95=[-.01, .1], valid_replicates=10000, invalid_replicates=0))
    return dict(training_seeds=[42, 43, 44],
                per_seed=[dict(training_seed=s, comparison=dict(outputs={'ModAvg': copy.deepcopy(values),
                                                                        'HeadAvg': copy.deepcopy(values)}))
                          for s in [42, 43, 44]],
                outputs={'ModAvg': copy.deepcopy(values), 'HeadAvg': copy.deepcopy(values)})


@pytest.mark.parametrize('problem', ['none', 'two_seeds', 'one_bad_output', 'CI_touches_zero',
                                     'RMSE_harm', 'invalid_draw', 'empty_draws'])
def test_insufficient_or_failed_evidence_cannot_change_backbone(problem):
    result = evidence()
    if problem == 'none':
        result = None
    elif problem == 'two_seeds':
        result['training_seeds'] = [42, 43]
    elif problem == 'one_bad_output':
        result['per_seed'][1]['comparison']['outputs']['HeadAvg']['spearman']['gain'] = -.01
    elif problem == 'CI_touches_zero':
        for values in result['outputs'].values():
            values['spearman']['ci95'][0] = 0
    elif problem == 'RMSE_harm':
        result['outputs']['HeadAvg']['rmse']['ci95'] = [-.1, -.01]
    elif problem == 'invalid_draw':
        result['outputs']['ModAvg']['spearman']['invalid_replicates'] = 1
    else:
        result['outputs']['ModAvg']['spearman']['valid_replicates'] = 0
    decision = week6.candidate_decision(result, [42, 43, 44])
    assert not decision['passes']
    assert week6.choose_backbone({'RoBERTa': decision})['recommendation'] == 'BERT'


def test_passes_pick_higher_mean_and_flag_tie():
    good = week6.candidate_decision(evidence(), [42, 43, 44])
    assert good['passes']
    assert week6.choose_backbone({'RoBERTa': good})['recommendation'] == 'RoBERTa'
    better = dict(good, mean_spearman=.8)
    assert week6.choose_backbone({'RoBERTa': good, 'DeBERTaV3': better})['recommendation'] == 'DeBERTaV3'
    assert week6.choose_backbone({'RoBERTa': good, 'DeBERTaV3': good})['reason'] == 'candidate_tie_requires_group_review'


def test_cli_missing_reference_never_produces_numerical_comparison(tmp_path):
    run = bundle(tmp_path/'synthetic_results.zip')
    inputs = tmp_path/'inputs.json'
    inputs.write_text(json.dumps(dict(reference_bundles={}, runs=[dict(task='nn', family='BERT', seed=42, path=run.name)])))
    output, report = tmp_path/'output', tmp_path/'report.md'
    subprocess.run([sys.executable, str(ROOT/'scripts/week6/cuong/compare_backbones.py'), '--inputs', str(inputs),
                    '--output', str(output), '--report', str(report), '--workers', '1'], check=True)
    status = json.loads((output/'STATUS.json').read_text())
    assert status['validated_slots'] == 0
    assert 'without explicit selected-split reference' in status['rejected'][0]['reason']
    assert not list(output.glob('*_vs_BERT.json'))
    assert 'chưa chấm' in report.read_text()


def test_cli_valid_pair_computes_but_one_seed_cannot_adopt(tmp_path):
    reference = bundle(tmp_path/'reference.zip')
    def change(meta, manifest, metrics, history):
        meta['config'].update(backbone=POLICY['backbones']['RoBERTa']['name'],
                              revision=POLICY['backbones']['RoBERTa']['revision'])
    candidate = bundle(tmp_path/'candidate.zip', mutation=change)
    inputs = tmp_path/'inputs.json'
    inputs.write_text(json.dumps(dict(reference_bundles={'nn': reference.name},
        runs=[dict(task='nn', family='RoBERTa', seed=42, path=candidate.name)])))
    policy = copy.deepcopy(POLICY)
    policy['bootstrap']['replicates'] = 10  # synthetic integration test only
    with zipfile.ZipFile(reference) as archive:
        policy['reference_manifests']['nn'] = hashlib.sha256(archive.read('split_manifest.json')).hexdigest()
    policy_path = tmp_path/'policy.json'
    policy_path.write_text(json.dumps(policy))
    output = tmp_path/'output'
    subprocess.run([sys.executable, str(ROOT/'scripts/week6/cuong/compare_backbones.py'), '--inputs', str(inputs),
                    '--protocol', str(policy_path), '--output', str(output),
                    '--report', str(tmp_path/'report.md'), '--workers', '1'], check=True)
    comparison = json.loads((output/'nn_RoBERTa_vs_BERT.json').read_text())
    assert comparison['training_seeds'] == [42]
    status = json.loads((output/'STATUS.json').read_text())
    assert status['validated_slots'] == 2
    assert (output/'PROTOCOL.json').read_bytes() == policy_path.read_bytes()
    assert hashlib.sha256((output/'PROTOCOL.json').read_bytes()).hexdigest() == status['policy_sha256']
    assert status['decisions']['nn']['RoBERTa']['reason'] == 'insufficient_paired_seeds'


def test_cli_rejects_same_size_reference_with_unpinned_ids(tmp_path):
    reference = bundle(tmp_path/'reference.zip')
    inputs = tmp_path/'inputs.json'
    inputs.write_text(json.dumps(dict(reference_bundles={'nn': reference.name}, runs=[])))
    output = tmp_path/'output'
    subprocess.run([sys.executable, str(ROOT/'scripts/week6/cuong/compare_backbones.py'), '--inputs', str(inputs),
                    '--output', str(output), '--report', str(tmp_path/'report.md'), '--workers', '1'], check=True)
    status = json.loads((output/'STATUS.json').read_text())
    assert status['validated_slots'] == 0
    assert status['reference_errors']['nn'] == 'Reference manifest differs from pinned protocol'


@pytest.mark.parametrize('corrupt', [False, True])
def test_dat_fetch_reuses_inventory_checked_deberta_members(tmp_path, monkeypatch, corrupt):
    spec = importlib.util.spec_from_file_location('fetch_dat_results', ROOT/'scripts/week6/cuong/fetch_dat_results.py')
    fetch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fetch)
    def change(meta, manifest, metrics, history):
        meta['config']['backbone'] = POLICY['backbones']['DeBERTaV3']['name']
    source = bundle(tmp_path/'source.zip', mutation=change)
    with zipfile.ZipFile(source) as archive:
        files = {name: archive.read(name) for name in archive.namelist()}
    files.update({'target_statistics.tsv': b'', 'error_groups.tsv': b''})
    tag = 'NN_DeBERTaV3_B2_seed42_full'
    ref = POLICY['source_datasets']['nn']['ref']
    root = tmp_path/'cache'/ref.replace('/', '__')/'v1'/tag
    root.mkdir(parents=True)
    inventory = []
    for name, data in files.items():
        member = 'dev/'+name
        target = root/member
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        inventory.append(dict(name=member, bytes=len(data), sha256=hashlib.sha256(data).hexdigest()))
    (root/'CONTENTS.json').write_text(json.dumps(dict(identity=dict(task='nn', model='B2', family='DeBERTaV3', seed=42), files=inventory)))
    policy = copy.deepcopy(POLICY)
    policy['reference_manifests']['nn'] = hashlib.sha256(files['split_manifest.json']).hexdigest()
    if corrupt:
        (root/'dev/predictions.tsv').write_bytes(b'corrupt')
    def no_network(*args):
        raise AssertionError('All requested members are cached')
    monkeypatch.setattr(fetch, 'small_file', no_network)
    if corrupt:
        with pytest.raises(ValueError, match='CONTENTS inventory'):
            fetch.fetch_run(('nn', 'DeBERTaV3', 42), tmp_path/'output', tmp_path/'cache', policy)
    else:
        run = fetch.fetch_run(('nn', 'DeBERTaV3', 42), tmp_path/'output', tmp_path/'cache', policy)
        assert run['small_members_match_inventory']
        assert not run['model_weights_downloaded']
        with zipfile.ZipFile(tmp_path/'output'/run['bundle']) as archive:
            assert archive.read('predictions.tsv') == files['predictions.tsv']
