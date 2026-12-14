"""Offline gates and replay checks; no model downloads or GPU training."""
import ast
import copy
import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / 'scripts/week7/dat'
spec = importlib.util.spec_from_file_location('week7_gate', HERE / 'recipe_gate.py')
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)


@pytest.mark.parametrize('family', gate.BACKBONES)
def test_smoke_does_not_require_or_open_a_recipe(tmp_path, family):
    name, config, recipe = gate.resolve_settings('nn', 'B2', 42, True, tmp_path/'absent.json', family)
    assert name == family and recipe is None
    assert config['smoke'] is True and config['epochs'] == 1 and config['smoke_rows'] == 16
    assert (config['backbone'], config['revision']) == gate.BACKBONES[family]


def locked_fixture():
    # Synthetic test-only approval/commit metadata, never shipped as a real recipe.
    return dict(status='locked', checkpoint_metric='dev_spearman', refit=False,
                source_commit='a'*40, approved_by=['dat', 'phat', 'cuong', 'khang'], params=gate.DEFAULT_PARAMS,
                tasks={t: dict(family='BERT', backbone=gate.BACKBONES['BERT'][0], revision=gate.BACKBONES['BERT'][1],
                               manifest_sha256=gate.manifest_digest({'fixture': t})) for t in ('nn', 'pv')})


def test_full_rejects_missing_pending_and_wrong_dataset(tmp_path):
    p = tmp_path/'recipe.json'
    with pytest.raises(ValueError, match='require recipe_final'):
        gate.resolve_settings('nn', 'B2', 42, False, p)
    r = locked_fixture()
    r['status'] = 'pending'
    p.write_text(json.dumps(r))
    with pytest.raises(ValueError, match='must be locked'):
        gate.resolve_settings('nn', 'B2', 42, False, p)
    r['status'] = 'locked'
    p.write_text(json.dumps(r))
    _, config, parsed = gate.resolve_settings('nn', 'B2', 43, False, p)
    assert config['epochs'] == 8 and config['smoke'] is False and 'smoke_rows' not in config
    gate.validate_recipe_manifest(parsed, 'nn', {'fixture': 'nn'})
    with pytest.raises(ValueError, match='split differs'):
        gate.validate_recipe_manifest(parsed, 'nn', {'fixture': 'different'})


def test_reject_unapproved_or_changed_recipe(tmp_path):
    p = tmp_path/'recipe.json'
    r = locked_fixture()
    r['approved_by'] = ['dat']
    p.write_text(json.dumps(r))
    with pytest.raises(ValueError, match='four team approvals'):
        gate.read_locked_recipe(p)
    r = locked_fixture()
    r['params'] = dict(r['params'], lr=1e-4)
    p.write_text(json.dumps(r))
    with pytest.raises(ValueError, match='regenerate/review'):
        gate.read_locked_recipe(p)


def test_replay_rejects_wrong_id_fallback_and_prediction():
    tree = ast.parse((HERE/'predict_replay.py').read_text(encoding='utf-8'))
    tree.body = [node for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef))]
    ns = {}
    exec(compile(tree, 'replay_helpers', 'exec'), ns)
    compare = ns['compare_dev_replay']
    frame = pd.DataFrame(dict(context_id=['a','b'], pred_Avg=[1.23456,2.34567], fallback_reason=['','ambiguous']))
    assert compare(frame, frame.copy(), ['Avg'])['matches_four_decimals']
    with pytest.raises(ValueError, match='ID/order'):
        compare(frame.iloc[::-1], frame, ['Avg'])
    changed = frame.copy()
    changed.loc[0, 'pred_Avg'] += .01
    with pytest.raises(ValueError, match='four decimal'):
        compare(changed, frame, ['Avg'])
    changed = frame.copy()
    changed.loc[0, 'fallback_reason'] = 'missing'
    with pytest.raises(ValueError, match='fallback'):
        compare(changed, frame, ['Avg'])


@pytest.mark.parametrize('expanded',[True,False])
def test_dev_reference_accepts_kaggle_expanded_folder_or_zip(tmp_path,expanded):
    import zipfile
    tree = ast.parse((HERE/'predict_replay.py').read_text(encoding='utf-8'))
    tree.body = [node for node in tree.body if isinstance(node,(ast.Import,ast.ImportFrom,ast.FunctionDef))]
    ns = {};exec(compile(tree,'replay_readers','exec'),ns)
    payload={'run_metadata.json':json.dumps({'task':'pv','seed':42}),
             'split_manifest.json':json.dumps({'fixture':True}),
             'predictions.tsv':'context_id\tpred_Avg\tfallback_reason\n001\t1.5\t\n002\t2.5\tambiguous\n'}
    if expanded:
        ref=tmp_path/'dev';ref.mkdir()
        for name,data in payload.items():(ref/name).write_text(data,encoding='utf-8')
    else:
        ref=tmp_path/'results.zip'
        with zipfile.ZipFile(ref,'w') as z:
            for name,data in payload.items():z.writestr(name,data)
    manifest,meta,frame=ns['read_dev_reference'](ref)
    assert manifest=={'fixture':True} and meta['task']=='pv'
    assert frame.context_id.tolist()==['001','002'] and frame.pred_Avg.tolist()==[1.5,2.5]


def test_predict_configuration_finds_exact_backbone_seed_folder(tmp_path):
    nb=json.loads((HERE/'05_PREDICT_REPLAY_week7.ipynb').read_text(encoding='utf-8'))
    source=next(''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code' and ''.join(c['source']).startswith("TASK = 'nn'"))
    source=source.replace('/kaggle/input',tmp_path.as_posix())
    run=tmp_path/'dataset'/'NN_DeBERTaV3_B2_seed42_full';run.mkdir(parents=True)
    (run/'best.pt').write_bytes(b'not loaded by config test');(run/'dev').mkdir()
    ns={'Path':Path};exec(source,ns)
    assert ns['MODEL_PATH']==run and ns['RESULTS_PATH']==run/'dev'
    assert ns['EXPECTED_BACKBONE']=='microsoft/deberta-v3-base'
    other=tmp_path/'duplicate'/'NN_DeBERTaV3_B2_seed42_full';other.mkdir(parents=True);(other/'best.pt').write_bytes(b'not loaded')
    with pytest.raises(ValueError,match='2 matching folders'):
        exec(source,{'Path':Path})


def test_five_source_only_notebooks_and_grid_data_gate_order():
    paths = sorted(HERE.glob('*.ipynb'))
    assert len(paths) == 5
    for path in paths:
        nb = json.loads(path.read_text(encoding='utf-8'))
        sources = []
        for cell in nb['cells']:
            if cell['cell_type'] == 'code':
                ast.parse(''.join(cell['source']))
                assert cell['outputs'] == [] and cell['execution_count'] is None
                sources.append(''.join(cell['source']))
        combined = '\n'.join(sources)
        assert '/kaggle/input/datasets/minhdat27/cosense-data' in combined
        if path.name.startswith('05_'):
            assert 'ALLOW_SMOKE_CHECKPOINT = False' in combined
            assert 'run_unlabeled_prediction(' in combined
        else:
            assert '_GRID_' in path.name
            assert 'SMOKE = False' in combined and 'EVALUATE_LOCAL_TEST = False' in combined
            assert combined.index('validate_grid_dataset(GRID_CONFIG') < combined.index('ALL_RUNS = execute_grid(')
            assert 'resolve_settings(' not in combined and 'read_locked_recipe(' not in combined
            assert 'self.encoder.float()' in combined and 'sentencepiece' in combined
            assert "GRID_BACKBONES" in combined and 'ALL_9_FULL_RUNS_READY' in combined
