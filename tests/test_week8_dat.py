"""Final-run gates and real tiny checkpoint reload; no pretrained/GPU claims."""
import copy
import importlib.util
import json
from pathlib import Path
import types
import zipfile

import numpy as np
import pandas as pd
import pytest

from test_pipeline import fixture_records
from compartment.splits import make_splits

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / 'scripts/week8/dat'
spec = importlib.util.spec_from_file_location('week8_runtime', HERE / 'final_runtime.py')
runtime = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runtime)


def notebook_scope(name):
    notebook = json.loads((HERE / name).read_text(encoding='utf-8'))
    ns = {}
    for item in notebook['cells']:
        source = ''.join(item['source'])
        if item['cell_type'] == 'code' and source.startswith(('# ===== data.py', '# ===== metrics.py', '# ===== tokenization.py', 'def compare_dev_replay')):
            exec(compile(source, name, 'exec'), ns)
    return notebook, ns


@pytest.mark.parametrize('task,variant,index', [('nn', 'B1', 1), ('nn', 'B2', 2), ('pv', 'B1', 3), ('pv', 'B2', 4)])
def test_four_notebooks_preserve_neural_code_and_final_settings(task, variant, index):
    import ast
    path = next(HERE.glob(f'0{index}_*.ipynb'))
    notebook = json.loads(path.read_text(encoding='utf-8'))
    base_name = f'NN_DeBERTaV3_{variant}_seed42_kaggle.ipynb' if task == 'nn' else f'PV_{variant}_kaggle.ipynb'
    original = json.loads((ROOT / 'notebooks' / base_name).read_text(encoding='utf-8'))
    for prefix, base_index in (('# ===== data.py', 6), ('# ===== tokenization.py', 8)):
        embedded = next(c for c in notebook['cells'] if ''.join(c['source']).startswith(prefix))
        assert embedded['source'] == original['cells'][base_index]['source']
    for item in notebook['cells']:
        if item['cell_type'] == 'code':
            ast.parse(''.join(item['source']))
            assert item['outputs'] == [] and item['execution_count'] is None
    config_source = next(''.join(c['source']) for c in notebook['cells'] if ''.join(c['source']).startswith('TASK ='))
    fake_torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: True))
    ns = dict(runtime.__dict__, os=types.SimpleNamespace(environ={}), torch=fake_torch)
    exec(config_source, ns)
    assert (ns['TASK'], ns['MODEL'], ns['SEED'], ns['SMOKE'], ns['EVALUATE_LOCAL_TEST']) == (task, variant, 44, False, True)
    source = '\n'.join(''.join(c['source']) for c in notebook['cells'] if c['cell_type'] == 'code')
    assert "evaluate_test=EVALUATE_LOCAL_TEST" in source
    assert "raise RuntimeError('Internal test" not in source
    import re
    assert not re.search(r'(?<![A-Za-z_])SEED\s*!=\s*42\b', source)
    assert 'AUTO_SMOKE' not in source
    assert not list(HERE.glob('05*.ipynb'))


def fixture_identity(monkeypatch, task='nn', variant='B2'):
    records = fixture_records(task, targets=8)
    manifest = make_splits(records)
    config = dict(runtime.PARAMS, backbone=runtime.BACKBONES[task][1], revision=runtime.BACKBONES[task][2],
                  seed=44, smoke=False, allow_cpu=False, log_every_batches=20)
    # Test-only dataset pin; production pins are checked separately on real local data.
    monkeypatch.setitem(runtime.DATASETS, task, dict(rows=len(records), manifest=runtime.canonical_hash(manifest),
        **{s: len(ids) for s, ids in manifest['partitions'].items()}))
    return records, manifest, config, runtime.final_identity(task, variant, config, manifest)


def test_recipe_split_disk_and_partial_gates(monkeypatch, tmp_path):
    records, manifest, config, identity = fixture_identity(monkeypatch)
    for changed in (dict(config, seed=43), dict(config, smoke=True), dict(config, lr=1e-4),
                    dict(config, revision='wrong'), dict(config, allow_cpu=True)):
        with pytest.raises(ValueError):
            runtime.final_identity('nn', 'B2', changed, manifest)
    changed = copy.deepcopy(manifest)
    changed['partitions']['dev'].reverse()
    with pytest.raises(ValueError, match='manifest differs'):
        runtime.final_identity('nn', 'B2', config, changed)
    with pytest.raises(OSError, match='GiB'):
        runtime.require_new_run(tmp_path / 'run', tmp_path, min_free_gib=10**12)
    run = tmp_path / 'run'
    run.mkdir()
    (run / 'existing.txt').write_text('keep', encoding='utf-8')
    with pytest.raises(ValueError, match='preserved'):
        runtime.require_new_run(run, tmp_path, min_free_gib=0)
    assert (run / 'existing.txt').read_text() == 'keep'


@pytest.mark.parametrize('task,variant,index', [('nn', 'B1', 1), ('nn', 'B2', 2), ('pv', 'B1', 3), ('pv', 'B2', 4)])
def test_tiny_checkpoint_reload_test_coverage_and_verified_export(monkeypatch, tmp_path, task, variant, index):
    torch = pytest.importorskip('torch')
    transformers = pytest.importorskip('transformers')
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors
    _, ns = notebook_scope(next(HERE.glob(f'0{index}_*.ipynb')).name)
    monkeypatch.setattr(runtime, 'np', np, raising=False)
    monkeypatch.setattr(runtime, 'pd', pd, raising=False)
    monkeypatch.setattr(runtime, 'SCHEMAS', ns['SCHEMAS'], raising=False)
    records, manifest, config, identity = fixture_identity(monkeypatch, task, variant)
    run = tmp_path / 'run'
    run.mkdir()
    vocab = {v: i for i, v in enumerate(['[PAD]', '[UNK]', '[CLS]', '[SEP]', '[MASK]', 'book', 'off',
        'contains', 'today', '.'] + [f'word{i}' for i in range(8)] + [f'example{i}' for i in range(3)])}
    backend = Tokenizer(models.WordPiece(vocab=vocab, unk_token='[UNK]'))
    backend.normalizer = normalizers.BertNormalizer(lowercase=True)
    backend.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    backend.post_processor = processors.TemplateProcessing(single='[CLS] $A [SEP]', special_tokens=[('[CLS]', 2), ('[SEP]', 3)])
    tokenizer = transformers.BertTokenizerFast(tokenizer_object=backend)
    encoder = transformers.BertModel(transformers.BertConfig(vocab_size=len(vocab), hidden_size=8,
        num_hidden_layers=1, num_attention_heads=2, intermediate_size=16, max_position_embeddings=128))
    model = ns['Regressor'](config['backbone'], len(ns['SCHEMAS'][task]['labels']), variant=variant, encoder=encoder)
    tokenizer.save_pretrained(run / 'tokenizer')
    model.encoder.config.save_pretrained(run / 'encoder_config')
    torch.save(dict(model=model.state_dict(), epoch=0), run / 'best.pt')
    (run / 'resume.pt').write_bytes(b'test-only optimizer fixture must never be exported')
    metadata = dict(task=task, model=variant, seed=44, config=config,
                    output_order=ns['SCHEMAS'][task]['labels'], actual_split_ids=manifest['partitions'],
                    fixture='tiny random BERT; not pretrained performance or GPU training evidence')
    for name, value in [('run_metadata.json', metadata), ('config.json', config), ('split_manifest.json', manifest)]:
        ns['dump'](run / name, value)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        for split in ('dev', 'test'):
            subset = [r for r in records if r['context_id'] in set(manifest['partitions'][split])]
            dataset = ns['EncodedDataset'](subset, tokenizer, config, variant)
            values = ns['predict'](model, dataset, config['batch_size'], torch.device('cpu'))
            frame = ns['prediction_frame'](subset, values, variant, 44, split, dataset.logs)
            ns['export_bundle'](run / split, frame, metadata, manifest)
        summary = runtime.validate_final_results(run, identity, ns['read_bundle'])
        assert {r['split'] for r in summary} == {'dev', 'test'}
        def checked_predict(path, features):
            assert all(all(x is None for x in r['labels'] + r['annotation_std']) for r in features)
            return ns['predict_checkpoint'](path, features)
        proof = runtime.replay_final_dev(run, records, manifest, identity, checked_predict, ns['compare_dev_replay'])
        marker, ready = runtime.export_final_run(run, tmp_path, identity, summary, proof, 1.0)
        assert marker.is_file() and ready['internal_test_verified'] and ready['saved_version_url'] is None
        model_zip = tmp_path / ready['files'][0]['name']
        runtime.verify_final_archive(model_zip, identity)
        with zipfile.ZipFile(model_zip) as archive:
            assert 'resume.pt' not in archive.namelist()
            assert 'test/results_bundle.zip' in archive.namelist()
        # Check the delivered checkpoint, not only the original working directory.
        io_ns = dict(ns)
        exec((ROOT / 'scripts/week7/dat/predict_io.py').read_text(encoding='utf-8'), io_ns)
        restored = tmp_path / 'restored'
        io_ns['restore_prediction_model'](model_zip, None, restored)
        runtime.replay_final_dev(restored, records, manifest, identity, ns['predict_checkpoint'], ns['compare_dev_replay'],
                                 reference_path=run / 'dev/predictions.tsv')
        assert (run / 'resume.pt').is_file()  # export preserves the working recovery file
        # An identity match without test evaluation must fail.
        metadata['actual_split_ids'] = {k: v for k, v in manifest['partitions'].items() if k != 'test'}
        ns['dump'](run / 'run_metadata.json', metadata)
        with pytest.raises(ValueError, match='full test evaluation'):
            runtime.validate_final_results(run, identity, ns['read_bundle'])
        # Tampered archives cannot receive a valid inventory result.
        with zipfile.ZipFile(model_zip, 'a') as archive, pytest.warns(UserWarning, match='Duplicate name'):
            archive.writestr('best.pt', b'corrupt duplicate')
        with pytest.raises(ValueError, match='duplicate'):
            runtime.verify_final_archive(model_zip, identity)
    finally:
        torch.set_num_threads(threads)


def test_replay_rejects_changed_predictions_and_fallback():
    _, ns = notebook_scope('02_NN_B2_DeBERTa_seed44_FINAL.ipynb')
    frame = pd.DataFrame(dict(context_id=['1'], pred_ModAvg=[1.0], pred_HeadAvg=[2.0], fallback_reason=['']))
    changed = frame.copy()
    changed['pred_ModAvg'] += .001
    with pytest.raises(ValueError, match='four decimal'):
        ns['compare_dev_replay'](changed, frame, ['ModAvg', 'HeadAvg'])
    changed = frame.copy()
    changed['fallback_reason'] = 'missing'
    with pytest.raises(ValueError, match='fallback'):
        ns['compare_dev_replay'](changed, frame, ['ModAvg', 'HeadAvg'])
