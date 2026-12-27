"""Final-test gates and isolated notebook delivery; synthetic results stay in tmp."""
import csv
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
import build_test_tables as tables

SPEC = importlib.util.spec_from_file_location('week8_notebooks', HERE/'build_notebooks.py')
notebooks = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(notebooks)
from compartment.artifacts import export_bundle
from compartment.artifacts import read_bundle
from compartment.data import dump


@pytest.fixture(scope='module')
def delivery(tmp_path_factory):
    directory = tmp_path_factory.mktemp('week8_notebooks')
    notebooks.build(directory)
    return directory


@pytest.mark.parametrize('task,seed', [('nn', 42), ('nn', 43), ('pv', 42), ('pv', 43)])
def test_delivery_preserves_training_code_and_executes_correct_seed(delivery, tmp_path, task, seed):
    family, model = ('DeBERTaV3', 'B1') if task == 'nn' else ('BERT', 'B2')
    source = ROOT/'notebooks'/('NN_DeBERTaV3_B1_seed42_kaggle.ipynb' if task == 'nn' else 'PV_B2_kaggle.ipynb')
    original = json.loads(source.read_text(encoding='utf-8'))
    nb = json.loads((delivery/f'{task.upper()}_{family}_{model}_seed{seed}_week8_kaggle.ipynb').read_text(encoding='utf-8'))
    for index in [6, 7, 8]:
        assert nb['cells'][index]['source'] == original['cells'][index]['source']
    assert all(not c.get('outputs') and c.get('execution_count') is None for c in nb['cells'] if c['cell_type'] == 'code')
    config = ''.join(nb['cells'][4]['source'])
    config = config.replace("'/kaggle/working/cosense_outputs'", repr(str(tmp_path)))
    namespace = dict(Path=Path, os=os)
    exec(config, namespace)
    assert namespace['SEED'] == seed and namespace['SPLIT_SEED'] == 42
    assert namespace['CONFIG']['seed'] == seed and namespace['CONFIG']['epochs'] == 8
    assert namespace['SMOKE'] is False and namespace['EVALUATE_LOCAL_TEST'] is True
    assert nb['metadata']['cosense']['training_seed'] == seed
    assert nb['metadata']['cosense']['internal_test'] is True
    if task == 'nn':
        assert namespace['NN_B1_VALIDATION_EVIDENCE']['separate_smoke_run'] is False
        assert namespace['NN_B1_VALIDATION_EVIDENCE']['core_cells_identical'] is True


def test_notebook_manifest_guard_ignores_json_whitespace_but_rejects_other_split(delivery):
    nb = json.loads((delivery/'PV_BERT_B2_seed42_week8_kaggle.ipynb').read_text(encoding='utf-8'))
    guard = ''.join(nb['cells'][10]['source']).split('# Compare manifest content,')[1]
    guard = '# Compare manifest content,'+guard
    policy = json.loads((HERE/'protocol.json').read_text(encoding='utf-8'))
    manifest = dict(task='pv', seed=42, partitions={split: [f'{split}-{i}' for i in range(count)]
                    for split, count in policy['partitions']['pv'].items()})
    namespace = dict(json=json, manifest=manifest, DATA_PROVENANCE=dict(split_rows=policy['partitions']['pv']),
                     WEEK8_MANIFEST_SHA256=tables.manifest_identity(manifest), WEEK8_PARTITIONS=policy['partitions']['pv'])
    exec(guard, namespace)
    manifest['partitions']['dev'].append('wrong-split-id')
    with pytest.raises(ValueError, match='Dat NN504/PV231'):
        exec(guard, namespace)


@pytest.fixture(scope='module')
def final_inputs(tmp_path_factory):
    directory = tmp_path_factory.mktemp('week8_synthetic')
    policy = json.loads((HERE/'protocol.json').read_text(encoding='utf-8'))
    policy['bootstrap']['replicates'] = 7
    data_zip = directory/'raw.zip'
    manifests, frames = {}, {}
    with zipfile.ZipFile(data_zip, 'w') as data_archive:
        for task in ['nn', 'pv']:
            labels = tables.SCHEMAS[task]['labels']
            policy['partitions'][task] = dict(train=8, dev=6, test=6)
            ids = {split: [f'{task}-{split}-{i}' for i in range(count)]
                   for split, count in policy['partitions'][task].items()}
            raw = io.StringIO()
            columns = ['ContextID', tables.SCHEMAS[task]['target'], *tables.SCHEMAS[task]['parts'], 'Context', *labels]
            writer = csv.DictWriter(raw, fieldnames=columns, delimiter='\t', lineterminator='\n')
            writer.writeheader()
            frames[task] = {}
            for split, split_ids in ids.items():
                rows = []
                for i, cid in enumerate(split_ids):
                    target = f'{task}-{split}-target-{i//2}'
                    row = dict(context_id=cid, task=task, target=target, context=f'{target} context {i}',
                               part1=target, part2='part', alignment_status='exact', split=split)
                    gold = 1.25 if split == 'train' else .5+(i % 5)*.75
                    for label in labels:
                        row['gold_'+label] = gold
                    rows.append(row)
                    values = dict(ContextID=cid, Context=row['context'])
                    values[tables.SCHEMAS[task]['target']] = target
                    values.update(zip(tables.SCHEMAS[task]['parts'], [target, 'part']))
                    values.update({label: gold for label in labels})
                    writer.writerow(values)
                frames[task][split] = pd.DataFrame(rows)
            raw_bytes = raw.getvalue().encode('utf-8')
            data_archive.writestr(f'en-{task}-train.tsv', raw_bytes)
            manifest = dict(task=task, seed=42, partitions=ids, source_sha256=tables.sha(raw_bytes))
            policy['reference_manifests'][task] = tables.manifest_identity(manifest)
            manifests[task] = manifest
    runs = []
    for task in ['nn', 'pv']:
        for model in ['B1', 'B2']:
            for seed in [42, 43, 44]:
                family = policy['chosen_backbones'][task]
                backbone = policy['backbones'][family]
                config = dict(policy['fixed_config'], seed=seed, backbone=backbone['name'], revision=backbone['revision'])
                meta = dict(task=task, model=model, seed=seed, output_order=tables.SCHEMAS[task]['labels'],
                    config=config, actual_split_ids=manifests[task]['partitions'], best_epoch=1, device='synthetic',
                    elapsed_seconds_this_invocation=1, model_revision_resolved=backbone['revision'])
                source = dict(task=task, model=model, seed=seed,
                    saved_version_url=f'https://www.kaggle.com/code/test/{task}-{model}-{seed}?scriptVersionId={seed}')
                prepared = {}
                for split in ['dev', 'test']:
                    frame = frames[task][split].copy().assign(model=model, seed=seed)
                    for label in tables.SCHEMAS[task]['labels']:
                        frame['pred_'+label] = frame['gold_'+label]+(.1 if model == 'B2' else .2)
                    prepared[split] = frame
                observed = tables.evaluate(prepared['dev'], task)[0]
                rmse = np.mean([value['rmse'] for value in observed['outputs'].values()])
                history = [dict(epoch=0, train_loss=1, dev_spearman=.5, dev_rmse=.5, seconds=1),
                           dict(epoch=1, train_loss=.5, dev_spearman=observed['mean_valid_output_spearman'], dev_rmse=rmse, seconds=1)]
                for split, frame in prepared.items():
                    folder = directory/f'{task}_{model}_{seed}_{split}'
                    export_bundle(folder, frame, meta, manifests[task], history)
                    source[split+'_bundle'] = str((folder/'results_bundle.zip').relative_to(directory))
                runs.append(source)
    inputs = directory/'runs.json'
    tables.write_json(inputs, dict(runs=runs))
    return directory, policy, inputs, data_zip


def mutate_zip(source, target, name, change):
    with zipfile.ZipFile(source) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    value = json.loads(members[name])
    change(value)
    members[name] = json.dumps(value).encode('utf-8')
    with zipfile.ZipFile(target, 'w', zipfile.ZIP_DEFLATED) as archive:
        for name, value in members.items():
            archive.writestr(name, value)
    return target


@pytest.mark.parametrize('problem,match', [
    ('dev_only', 'train/dev/test'), ('smoke', 'locked recipe'), ('split', 'frozen Dat'),
    ('metric', 'recomputation'), ('epoch', 'selected by dev Spearman')])
def test_invalid_or_legacy_sources_cannot_enter_final_tables(final_inputs, tmp_path, problem, match):
    directory, policy, _, _ = final_inputs
    dev, test = [directory/f'nn_B1_42_{split}/results_bundle.zip' for split in ['dev', 'test']]
    def change(value):
        if problem == 'dev_only':
            del value['actual_split_ids']['test']
        elif problem == 'smoke':
            value['config']['smoke'] = True
        elif problem == 'split':
            value['partitions']['test'][0] = 'another-test-id'
        elif problem == 'metric':
            value['outputs']['ModAvg']['rmse'] += .1
        else:
            value['best_epoch'] = 0
    member = 'metrics.json' if problem == 'metric' else 'split_manifest.json' if problem == 'split' else 'run_metadata.json'
    a = mutate_zip(dev, tmp_path/'dev.zip', member, change)
    b = mutate_zip(test, tmp_path/'test.zip', member, change)
    with pytest.raises(ValueError, match=match):
        tables.inspect_pair(a, b, ('nn', 'B1', 42), policy)


def test_all_twelve_sources_produce_separate_dev_test_and_train_only_b0(final_inputs, tmp_path):
    _, policy, inputs, data = final_inputs
    out = tmp_path/'complete'
    audit = tables.analyze(inputs, data, policy, out)
    assert audit['state'] == 'COMPLETE_FINAL_TEST_TABLES' and audit['accepted_final_run_pairs'] == 12
    assert all(row['train_means'][next(iter(row['train_means']))] == 1.25 for row in audit['b0'].values())
    assert all(not row['fitted_on_dev_or_test'] and row['raw_dev_test_gold_text_checked'] for row in audit['b0'].values())
    for split in ['dev', 'test']:
        with (out/f'{split}_summary_metrics.csv').open(encoding='utf-8') as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == 9 and {r['split'] for r in rows} == {split}
        assert all(r['rmse_sd'] == r['spearman_mean'] == '' for r in rows if r['model'] == 'B0')
    assert audit['paired_seeds'] == dict(nn=[42, 43, 44], pv=[42, 43, 44])
    assert 'B2 − B1' in (out/'results.md').read_text(encoding='utf-8')
    assert not audit['model_weights_verified'] and not audit['gpu_training_executed_by_analyzer']


def test_partial_seed_coverage_is_explicit_and_never_implies_three_seeds(final_inputs, tmp_path):
    directory, policy, inputs, data = final_inputs
    original = json.loads(inputs.read_text(encoding='utf-8'))
    original['runs'] = [r for r in original['runs'] if r['task'] == 'pv' and r['seed'] == 42]
    path = directory/'partial.json'
    tables.write_json(path, original)
    out = tmp_path/'partial'
    audit = tables.analyze(path, data, policy, out)
    assert audit['state'] == 'PARTIAL_FINAL_RUNS' and len(audit['missing']) == 10
    assert audit['paired_seeds'] == dict(pv=[42])
    with (out/'test_summary_metrics.csv').open(encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    assert all(r['rmse_sd'] == '' for r in rows)
    assert all(r['fitted_seed_count'] == '1' for r in rows if r['model'] != 'B0')


def test_empty_matrix_never_reads_raw_data_or_creates_fake_scores(tmp_path):
    policy = json.loads((HERE/'protocol.json').read_text(encoding='utf-8'))
    inputs = tmp_path/'empty.json'
    tables.write_json(inputs, dict(runs=[]))
    audit = tables.analyze(inputs, tmp_path/'does-not-exist.zip', policy, tmp_path/'empty')
    assert audit['state'] == 'WAITING_FINAL_RUNS' and len(audit['missing']) == 12
    assert not audit['internal_test_evaluated_this_analysis'] and audit['point_rows'] == 0
    assert not (tmp_path/'empty/test_summary_metrics.csv').exists()


@pytest.mark.parametrize('problem,match', [('duplicate', 'duplicate'), ('url', 'saved-version')])
def test_catalog_rejects_duplicates_and_nonversioned_links(final_inputs, tmp_path, problem, match):
    directory, policy, inputs, _ = final_inputs
    original = json.loads(inputs.read_text(encoding='utf-8'))
    if problem == 'duplicate':
        original['runs'].append(original['runs'][0])
    else:
        original['runs'][0]['saved_version_url'] = 'https://www.kaggle.com/code/test/draft'
    path = directory/f'{problem}.json'
    tables.write_json(path, original)
    with pytest.raises(ValueError, match=match):
        tables.read_catalog(path, policy)


def test_cli_freezes_protocol_and_refuses_overwriting_an_analysis(tmp_path):
    out = tmp_path/'empty'
    command = [sys.executable, str(HERE/'build_test_tables.py'), '--inputs', str(HERE/'runs.template.json'),
               '--data-zip', str(tmp_path/'not-needed.zip'), '--output', str(out)]
    subprocess.run(command, check=True)
    assert (out/'PROTOCOL.json').read_bytes() == (HERE/'protocol.json').read_bytes()
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 2 and 'never overwrite' in result.stderr


def test_export_cell_produces_a_small_test_zip_with_the_expected_name(delivery, final_inputs, tmp_path):
    directory, policy, _, _ = final_inputs
    nb = json.loads((delivery/'NN_DeBERTaV3_B1_seed43_week8_kaggle.ipynb').read_text(encoding='utf-8'))
    run = directory/'nn_B1_43_test'
    # Mirror the real run/test layout without a model or GPU.
    root = tmp_path/'run'
    (root/'test').mkdir(parents=True)
    import shutil
    shutil.copy2(run/'results_bundle.zip', root/'test/results_bundle.zip')
    with zipfile.ZipFile(run/'results_bundle.zip') as archive:
        manifest = json.loads(archive.read('split_manifest.json'))
    namespace = dict(RUN_ROOT=root, PUBLISH_ROOT=tmp_path, read_bundle=read_bundle, dump=dump,
        WEEK8_PARTITIONS=policy['partitions']['nn'], WEEK8_RUN='nn-synthetic-export',
        WEEK8_RECIPE_SHA256=policy['recipe_sha256'], WEEK8_MANIFEST_SHA256=policy['reference_manifests']['nn'],
        TASK='nn', MODEL='B1', SEED=43, EVALUATE_LOCAL_TEST=True, SMOKE=False, manifest=manifest,
        NN_B1_VALIDATION_EVIDENCE=dict(mode='synthetic_test_basis', separate_smoke_run=False))
    exec(''.join(nb['cells'][-1]['source']), namespace)
    out = tmp_path/'NN_DeBERTaV3_B1_seed43_full_test_results.zip'
    assert out.read_bytes() == (run/'results_bundle.zip').read_bytes()
    info = json.loads((tmp_path/'NN_DeBERTaV3_B1_seed43_full_FINAL_RUN.json').read_text(encoding='utf-8'))
    assert info['test_results_bytes'] == out.stat().st_size
    assert not info['best_checkpoint_present']  # does not invent checkpoint verification
    assert info['validation_basis']['mode'] == 'synthetic_test_basis'
    assert info['repo_smoke_saved_version_url'] is None


def test_raw_source_gold_is_checked_separately_from_b0_fitting(final_inputs):
    directory, policy, _, data = final_inputs
    pair = tables.inspect_pair(directory/'nn_B1_42_dev/results_bundle.zip',
                               directory/'nn_B1_42_test/results_bundle.zip', ('nn', 'B1', 42), policy)
    pair['test']['frame'].loc[0, 'gold_ModAvg'] += .25
    with pytest.raises(ValueError, match='gold differs from raw source'):
        tables.train_mean_baseline(pair, data, 'nn')


@pytest.mark.parametrize('url,valid', [
    ('https://www.kaggle.com/code/test/run?scriptVersionId=123', True),
    ('https://kaggle.com/code/test/run/notebook?scriptVersionId=123', True),
    ('https://www.kaggle.com/code/?scriptVersionId=123', False),
    ('https://notkaggle.com/code/test/run?scriptVersionId=123', False),
    ('https://www.kaggle.com/code/test/run?scriptVersionId=0', False),
])
def test_saved_version_links_support_both_kaggle_hostnames(url, valid):
    assert tables.saved_version(url) is valid


def test_nn_full_config_no_longer_requires_smoke_url(delivery, tmp_path):
    nb = json.loads((delivery/'NN_DeBERTaV3_B1_seed43_week8_kaggle.ipynb').read_text(encoding='utf-8'))
    config = ''.join(nb['cells'][4]['source']).replace("'/kaggle/working/cosense_outputs'", repr(str(tmp_path)))
    assert 'Wait for Khang' not in config
    assert 'NN_B1_SMOKE_SAVED_VERSION_URL' not in config
    namespace = dict(Path=Path, os=os)
    exec(config, namespace)
    assert namespace['SEED'] == 43 and namespace['SPLIT_SEED'] == 42
    assert namespace['NN_B1_VALIDATION_EVIDENCE']['mode'] == 'audited_full_seed44_same_core_no_separate_smoke'
    assert namespace['NN_B1_VALIDATION_EVIDENCE']['group_plan_smoke_amendment_verified'] is False


def test_delivery_metadata_describes_source_generation_not_training_status(delivery):
    data = json.loads((delivery/'artifacts.json').read_text(encoding='utf-8'))['notebook_delivery']
    assert data['version'] == 'week8-cuong-notebooks-v4'
    assert all(row['builder_execution'] == 'generation_only' and not row['outputs_embedded']
               and row['run_status_source'] == '../../../handoff/week8/cuong.md' for row in data['notebooks'])


def test_rebuilding_notebooks_preserves_existing_artifact_evidence(delivery):
    path = delivery/'artifacts.json'
    manifest = json.loads(path.read_text(encoding='utf-8'))
    manifest.update(receipts={'fixture_only': 'retained'}, analysis={'accepted_final_run_pairs': 0},
                    checks={'fixture_only': True})
    path.write_text(json.dumps(manifest), encoding='utf-8')
    notebooks.build(delivery)
    rebuilt = json.loads(path.read_text(encoding='utf-8'))
    for key in ('receipts', 'analysis', 'checks', 'nn_b1_validation'):
        assert rebuilt[key] == manifest[key]
    assert {p.name for p in delivery.glob('*.json')} == {'artifacts.json'}



@pytest.mark.parametrize('problem', ['seed', 'smoke', 'test', 'split_seed', 'lr'])
def test_skipping_smoke_keeps_final_recipe_guards(delivery, tmp_path, problem):
    nb = json.loads((delivery/'NN_DeBERTaV3_B1_seed42_week8_kaggle.ipynb').read_text(encoding='utf-8'))
    config = ''.join(nb['cells'][4]['source']).replace("'/kaggle/working/cosense_outputs'", repr(str(tmp_path)))
    changes = dict(seed=('SEED = 42\n', 'SEED = 44\n'), smoke=('SMOKE = False', 'SMOKE = True'),
        test=('EVALUATE_LOCAL_TEST = True', 'EVALUATE_LOCAL_TEST = False'),
        split_seed=('SPLIT_SEED = 42', 'SPLIT_SEED = 43'), lr=('lr=2e-5', 'lr=1e-5'))
    before, after = changes[problem]
    config = config.replace(before, after, 1)
    with pytest.raises(ValueError):
        exec(config, dict(Path=Path, os=os))


@pytest.mark.parametrize('problem', [None, 'recipe_sha256', 'test_results_sha256'])
def test_optional_final_marker_must_match_identity_recipe_and_test(final_inputs, problem):
    directory, policy, inputs, _ = final_inputs
    supplied = json.loads(inputs.read_text(encoding='utf-8'))
    supplied['runs'] = [supplied['runs'][0]]
    row = supplied['runs'][0]
    test_path = directory/row['test_bundle']
    marker = dict(version='week8-final-run-v1', task=row['task'], model=row['model'], seed=row['seed'],
        recipe_sha256=policy['recipe_sha256'], manifest_sha256=policy['reference_manifests']['nn'],
        split_rows=policy['partitions']['nn'], evaluate_local_test=True, smoke=False, refit=False,
        checkpoint_selection='dev_spearman', test_results_bytes=test_path.stat().st_size,
        test_results_sha256=tables.sha(test_path.read_bytes()), best_checkpoint_present=True)
    if problem:
        marker[problem] = 'wrong'
    marker_path = directory/f'marker-{problem}.json'
    tables.write_json(marker_path, marker)
    row['final_run_marker'] = marker_path.name
    path = directory/f'marker-inputs-{problem}.json'
    tables.write_json(path, supplied)
    if problem:
        with pytest.raises(ValueError, match='Final-run marker mismatch'):
            tables.read_catalog(path, policy)
    else:
        catalog, _ = tables.read_catalog(path, policy)
        observed = catalog['nn', 'B1', 42]['final_run_marker']
        assert observed['identity_recipe_test_digest_verified']
        assert observed['best_checkpoint_present_exporter_reported'] is True
        assert not observed['model_weights_independently_verified']


def test_render_reproduces_point_results_sources_and_scope_limits(final_inputs, tmp_path):
    _, policy, inputs, data = final_inputs
    output = tmp_path/'reproducible-report'
    audit = tables.analyze(inputs, data, policy, output)
    report = (output/'results.md').read_text(encoding='utf-8')
    assert 'Kết quả theo seed, dev và test riêng' in report
    assert 'https://www.kaggle.com/code/test/nn-B1-42?scriptVersionId=42' in report
    assert 'không phải tổng runtime notebook' in report
    assert 'không chứng nhận hoàn thành bàn giao model' in report
    assert not audit['formal_week8_completion_certified']
    assert set(audit['analysis_environment']['packages']) == {'numpy', 'pandas', 'scipy'}
    # Error improvement is positive in compare_systems; the displayed B2-B1 effect is negative.
    assert '| rmse | -0.100000 | [-0.100000, -0.100000] |' in report
