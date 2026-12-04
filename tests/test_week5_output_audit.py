"""Synthetic fixtures catch corrupted manifests and reordered test outputs."""
import hashlib
import importlib.util
import json
from pathlib import Path
import zipfile

import pytest

ROOT = Path(__file__).resolve().parents[1]


def checker():
    path = ROOT / 'scripts/week5/dat/check_kaggle_outputs.py'
    spec = importlib.util.spec_from_file_location('week5_output_audit', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.check_archive


def fixture(tmp_path, ids=('1', '2'), bad_hash=False):
    input_path = tmp_path / 'input.tsv'
    input_path.write_text('ContextID\tParticleVerb\tBase\tParticle\tContext\n1\ttake off\ttake\toff\tThey take off.\n2\ttake off\ttake\toff\tWe take off.\n', encoding='utf-8')
    environment = dict(device='Tesla T4', python='fixture', packages={})
    files = {
        'predictions.tsv': ('context_id\tpred_Avg\n' + ''.join(f'{i}\t2.5\n' for i in ids)).encode(),
        'en-pv-pred.tsv': ''.join(f'{i}\t2.5\n' for i in ids).encode(),
    }
    manifest = dict(task='pv', model='B2', seed=43, rows=2, output_order=['Avg'], missing_ids=0,
                    purpose='week5_unlabeled_test_rehearsal', test_metrics_computed=False,
                    input_sha256=hashlib.sha256(input_path.read_bytes()).hexdigest(),
                    elapsed_seconds=1.0, fallback_rows=0, **environment,
                    files={n: dict(bytes=len(b), sha256=hashlib.sha256(b).hexdigest()) for n, b in files.items()})
    if bad_hash:
        manifest['files']['predictions.tsv']['sha256'] = '0' * 64
    path = tmp_path / 'output.zip'
    with zipfile.ZipFile(path, 'w') as archive:
        for name, data in files.items():
            archive.writestr(name, data)
        archive.writestr('PREDICT_MANIFEST.json', json.dumps(manifest))
    return path, input_path, environment


def test_detects_manifest_hash_mismatch_without_scoring(tmp_path):
    path, input_path, environment = fixture(tmp_path, bad_hash=True)
    with pytest.raises(AssertionError, match='hash/size mismatch'):
        checker()(path, 'pv', input_path, ['1','2'], environment, tmp_path/'out')
    assert not (tmp_path/'out').exists()


def test_rejects_output_id_order_different_from_frozen_test(tmp_path):
    path, input_path, environment = fixture(tmp_path, ids=('2','1'))
    with pytest.raises(AssertionError):
        checker()(path, 'pv', input_path, ['1','2'], environment, tmp_path/'out')
    assert not (tmp_path/'out').exists()
