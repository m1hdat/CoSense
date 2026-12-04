"""Inference input/ZIP failures must be detected before loading real weights."""
import json
from pathlib import Path
import zipfile

import pytest

ROOT = Path(__file__).resolve().parents[1]


def prediction_helpers():
    nb = json.loads((ROOT / 'notebooks/PREDICT_kaggle.ipynb').read_text(encoding='utf-8'))
    ns = {}
    for index in (3, 6):
        exec(''.join(nb['cells'][index]['source']), ns)
    return ns


def test_reject_gold_input_before_loading_checkpoint(tmp_path):
    ns = prediction_helpers()
    path = tmp_path / 'input.tsv'
    path.write_text('ContextID\tParticleVerb\tBase\tParticle\tContext\tAvg\n1\ttake off\ttake\toff\tThey take off.\t3\n')
    with pytest.raises(ValueError, match='no gold'):
        ns['run_unlabeled_prediction']('nonexistent.zip', None, path, 'pv', tmp_path / 'out')


def test_require_model_selection_in_combined_archive(tmp_path):
    ns = prediction_helpers()
    path = tmp_path / 'models.zip'
    with zipfile.ZipFile(path, 'w') as archive:
        archive.writestr('NN_B1/best.pt', b'x')
        archive.writestr('NN_B2/best.pt', b'y')
    with pytest.raises(ValueError, match='MODEL_PREFIX explicitly'):
        ns['restore_prediction_model'](path, None, tmp_path / 'restored')
    assert not (tmp_path / 'restored').exists()


def test_ready_notebooks_stop_at_blank_paths():
    for p in sorted((ROOT / 'scripts/week4/dat').glob('*.ipynb')):
        nb = json.loads(p.read_text(encoding='utf-8'))
        first_code = next(''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code')
        with pytest.raises(ValueError, match='chưa điền'):
            exec(first_code, {})


def test_restore_kaggle_extracted_model_folder(tmp_path):
    nb = json.loads((ROOT / 'scripts/week4/dat/02_PREDICT_NN_B2_seed43.ipynb').read_text(encoding='utf-8'))
    ns = {}
    exec(''.join(nb['cells'][6]['source']), ns)
    source = tmp_path / 'bundle/NN_B2_seed43_full'
    files = ['best.pt', 'run_metadata.json', 'encoder_config/config.json', 'tokenizer/tokenizer_config.json']
    for name in files:
        p = source / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(name.encode())
    for i, model_path in enumerate([source, source.parent]):
        out = tmp_path / f'out{i}'
        ns['restore_prediction_model'](model_path, 'NN_B2_seed43_full/', out)
        for name in files: assert (out / name).read_bytes() == (source / name).read_bytes()
