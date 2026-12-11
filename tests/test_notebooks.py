"""Notebook structure checks; no local training or pretrained downloads."""
import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_notebooks_run_without_local_source_or_generator():
    for name in ['NN_B1', 'NN_B2', 'PV_B1', 'PV_B2']:
        variant = name.split('_', 1)[1]
        nb = json.loads((ROOT / f'notebooks/{name}_kaggle.ipynb').read_text(encoding='utf-8'))
        assert nb['metadata']['cosense']['standalone'] is True
        assert nb['metadata']['cosense']['model'] == variant
        for cell in nb['cells']:
            if cell['cell_type'] != 'code':
                continue
            tree = ast.parse(''.join(cell['source']))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    assert node.level == 0
                    assert not (node.module or '').startswith('compartment')
                if isinstance(node, ast.Import):
                    assert all(not alias.name.startswith('compartment') for alias in node.names)


SHARED = {
    'data': ['occurrences', 'forms', 'align', 'load_records', 'audit', 'duplicates'],
    'splits': ['make_splits', 'validate_splits', 'fingerprint'],
    'metrics': ['correlation', 'evaluate', 'compare_predictions', 'error_groups'],
    'artifacts': ['prediction_frame', 'export_bundle', 'read_bundle', 'write_submission', 'validate_submission'],
}


def functions(code):
    return {node.name: ast.dump(node) for node in ast.parse(code).body
            if isinstance(node, ast.FunctionDef)}


def test_notebook_shared_code_matches_src():
    expected = {}
    for module, names in SHARED.items():
        found = functions((ROOT / f'src/compartment/{module}.py').read_text(encoding='utf-8'))
        expected.update({name: found[name] for name in names})
    for path in sorted((ROOT / 'notebooks').glob('*.ipynb')):
        notebook = json.loads(path.read_text(encoding='utf-8'))
        # Utility notebooks (for example offline artifact verification) do not
        # embed the training pipeline and therefore have no shared-code contract.
        if not notebook.get('metadata', {}).get('cosense', {}).get('standalone', False):
            continue
        actual = {}
        for cell in notebook['cells']:
            if cell['cell_type'] == 'code':
                actual.update(functions(''.join(cell['source'])))
        mismatches = [name for name in expected if actual.get(name) != expected[name]]
        assert not mismatches, (path.name, mismatches)


def test_pv_roberta_seed42_notebook_contract():
    path = ROOT / 'notebooks/PV_RoBERTa_B1_B2_seed42_kaggle.ipynb'
    nb = json.loads(path.read_text(encoding='utf-8'))
    metadata = nb['metadata']['cosense']
    assert metadata['standalone'] is True
    assert metadata['model'] == 'B1+B2'
    assert metadata['backbone_family'] == 'RoBERTa'
    assert metadata['training_seed'] == metadata['split_seed'] == 42
    assert metadata['preprocessing_gate'] is True
    assert metadata['internal_test'] is False

    joined = '\n'.join(''.join(cell['source']) for cell in nb['cells'])
    required = [
        "backbone='FacebookAI/roberta-base'",
        "revision='e2da8e2f811d1448a5b465c236feacd80ffbac7b'",
        "MODELS = ('B1', 'B2')",
        "EVALUATE_LOCAL_TEST = False",
        "expected_b2_fallback = {'train': 174, 'dev': 32, 'test': 25}",
        "sum(encoded['part1_mask'])",
        "sum(encoded['part2_mask'])",
        "PREPROCESSING_GATE.get('status') != 'PASS'",
        "for variant in MODELS:",
        "family=NOTEBOOK_FAMILY",
        "SEED_EXTENSION_GATE = decisions['B2']['classification']",
        "frames['B1']['context_id']",
        "frames['B2']['context_id']",
        "paired_summary, _paired_frame = compare_predictions(",
        "'paired_b2_minus_b1': paired_summary",
    ]
    for value in required:
        assert value in joined
    assert "frames['B1']['ContextID']" not in joined
    assert "frames['B2']['ContextID']" not in joined
    assert "'paired_b2_minus_b1': paired," not in joined

    for cell in nb['cells']:
        if cell['cell_type'] != 'code':
            continue
        tree = ast.parse(''.join(cell['source']))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert node.level == 0
                assert not (node.module or '').startswith('compartment')
            if isinstance(node, ast.Import):
                assert all(not alias.name.startswith('compartment') for alias in node.names)


def test_pv_roberta_extension_notebook_contracts():
    for seed in (43, 44):
        path = ROOT / f'notebooks/PV_RoBERTa_B1_B2_seed{seed}_kaggle.ipynb'
        nb = json.loads(path.read_text(encoding='utf-8'))
        metadata = nb['metadata']['cosense']
        assert metadata['standalone'] is True
        assert metadata['model'] == 'B1+B2'
        assert metadata['training_seed'] == seed
        assert metadata['split_seed'] == 42
        assert metadata['internal_test'] is False
        assert metadata['extension_gate_source'] == 'PV_RoBERTa_seed42_decision.json'

        joined = '\n'.join(''.join(cell['source']) for cell in nb['cells'])
        assert f'SEED = {seed}\nSPLIT_SEED = 42' in joined
        assert f"SEED != {seed} or SPLIT_SEED != 42" in joined
        assert f'PV_RoBERTa_seed{seed}_preprocessing_gate.json' in joined
        assert f'PV_RoBERTa_seed{seed}_decision.json' in joined
        assert "MODELS = ('B1', 'B2')" in joined
        assert "EVALUATE_LOCAL_TEST = False" in joined
        assert "paired_summary, _paired_frame = compare_predictions(" in joined
        assert "frames['B1']['context_id']" in joined

        for cell in nb['cells']:
            if cell['cell_type'] != 'code':
                continue
            tree = ast.parse(''.join(cell['source']))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    assert node.level == 0
                    assert not (node.module or '').startswith('compartment')
                if isinstance(node, ast.Import):
                    assert all(not alias.name.startswith('compartment') for alias in node.names)
