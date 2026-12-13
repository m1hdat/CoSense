"""I/O helpers embedded verbatim in PREDICT_kaggle.ipynb."""
import csv
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import time
import zipfile


def restore_prediction_model(archive_path, prefix, destination):
    destination = Path(destination).resolve()
    archive_path = Path(archive_path)
    if archive_path.is_dir():
        # Kaggle may expose uploaded ZIP contents as directories.
        root = archive_path if (archive_path / 'best.pt').is_file() else archive_path / (prefix or '')
        if not root.resolve().is_relative_to(archive_path.resolve()):
            raise ValueError('Unsafe model prefix')
        required = ['best.pt', 'run_metadata.json', 'tokenizer/tokenizer_config.json', 'encoder_config/config.json']
        if any(not (root / n).is_file() for n in required):
            raise ValueError('MODEL_PATH must be a checkpoint folder or a bundle folder with MODEL_PREFIX')
        for name in ['best.pt', 'run_metadata.json', 'config.json', 'tokenizer', 'encoder_config']:
            src = root / name
            if src.is_dir():
                shutil.copytree(src, destination / name)
            elif src.is_file():
                destination.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, destination / name)
        return str(root.relative_to(archive_path))
    with zipfile.ZipFile(archive_path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError('Duplicate names in model ZIP')
        candidates = [n[:-len('best.pt')] for n in names if n == 'best.pt' or n.endswith('/best.pt')]
        if prefix is None:
            if len(candidates) != 1:
                raise ValueError(f'Set MODEL_PREFIX explicitly; model roots: {candidates}')
            prefix = candidates[0]
        if prefix not in candidates:
            raise ValueError('MODEL_PREFIX does not point to best.pt')
        chosen = {}
        for name in names:
            if not name.startswith(prefix):
                continue
            relative = name[len(prefix):]
            if relative in ('best.pt', 'run_metadata.json', 'config.json') or relative.startswith(('tokenizer/', 'encoder_config/')):
                if name.endswith('/'):
                    continue
                target = (destination / relative).resolve()
                if not target.is_relative_to(destination):
                    raise ValueError('Unsafe model ZIP path')
                chosen[name] = target
        required = ['best.pt', 'run_metadata.json', 'tokenizer/tokenizer_config.json', 'encoder_config/config.json']
        if any(prefix + n not in chosen for n in required):
            raise ValueError('Model ZIP lacks weights, metadata, tokenizer or encoder config')
        if sum(archive.getinfo(n).file_size for n in chosen) > 2_000_000_000:
            raise ValueError('Inference model exceeds 2 GB')
        for name, target in chosen.items():
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(name) as src, target.open('wb') as dst:
                shutil.copyfileobj(src, dst)
    return prefix


def run_unlabeled_prediction(model_zip, model_prefix, input_tsv, task, output_dir, expected_model=None, expected_seed=None, expected_backbone=None, allow_smoke=False, expected_config=None):
    if task not in SCHEMAS:
        raise ValueError('TASK must be nn or pv')
    input_tsv = Path(input_tsv)
    with input_tsv.open(encoding='utf-8-sig', newline='') as stream:
        fields = csv.DictReader(stream, delimiter='\t').fieldnames or []
    forbidden = set(SCHEMAS[task]['labels'] + SCHEMAS[task]['std']) & set(fields)
    if forbidden:
        raise ValueError(f'Input must have no gold/Std columns; remove: {sorted(forbidden)}')
    records = load_records(input_tsv, task, labeled=False)
    assert all(all(x is None for x in r['labels'] + r['annotation_std']) for r in records)
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError('Output folder is not empty; choose a new folder')
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix='predict-', dir=output_dir) as temp:
        root = Path(temp)
        prefix = restore_prediction_model(model_zip, model_prefix, root)
        meta = json.loads((root / 'run_metadata.json').read_text(encoding='utf-8'))
        if meta.get('config', {}).get('smoke') and not allow_smoke:
            raise ValueError('Smoke checkpoint rejected; use a full run or explicitly enable smoke replay.')
        if expected_backbone is not None and meta['config']['backbone'] != expected_backbone:
            raise ValueError('Checkpoint backbone differs from selected recipe.')
        if expected_config is not None and meta['config'] != expected_config:
            raise ValueError('Checkpoint config differs from replay reference results.')
        if meta['task'] != task:
            raise ValueError('Checkpoint task differs from TASK')
        if expected_model is not None and meta['model'] != expected_model:
            raise ValueError(f'Wrong model: expected {expected_model}, found {meta["model"]}')
        if expected_seed is not None and meta['seed'] != expected_seed:
            raise ValueError(f'Wrong seed: expected {expected_seed}, found {meta["seed"]}')
        frame, metadata = predict_checkpoint(root, records)
    elapsed = time.perf_counter() - started
    ids = [r['context_id'] for r in records]
    if frame['context_id'].astype(str).tolist() != ids:
        raise ValueError('Prediction ID order differs from input')
    if metadata.get('output_order') is None:
        metadata = dict(metadata, output_order=SCHEMAS[task]['labels'])
    submission = output_dir / f'en-{task}-pred.tsv'
    write_submission(submission, records, frame, metadata)
    assert validate_submission(submission, ids, task)
    columns = ['context_id'] + ['pred_' + o for o in SCHEMAS[task]['labels']]
    frame[columns].to_csv(output_dir / 'predictions.tsv', sep='\t', index=False)
    import torch
    import importlib.metadata
    import platform
    manifest = dict(task=task, model=metadata['model'], seed=metadata['seed'], rows=len(records),
                    output_order=SCHEMAS[task]['labels'], input_sha256=hashlib.sha256(input_tsv.read_bytes()).hexdigest(),
                    model_prefix=prefix, model_zip_name=Path(model_zip).name,
                    elapsed_seconds=elapsed, timing_scope='model extraction/load, tokenization and inference; excludes TSV read/export',
                    device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
                    packages={n: importlib.metadata.version(n) for n in ['torch', 'transformers', 'tokenizers', 'numpy', 'pandas', 'scipy']},
                    python=platform.python_version(), fallback_rows=int(frame['fallback_reason'].fillna('').astype(str).str.len().gt(0).sum()),
                    missing_ids=0, submission_valid=True, official_format_confirmed=False)
    manifest['files'] = {p.name: dict(bytes=p.stat().st_size, sha256=hashlib.sha256(p.read_bytes()).hexdigest())
                         for p in [submission, output_dir / 'predictions.tsv']}
    (output_dir / 'PREDICT_MANIFEST.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print('PREDICTIONS_READY:', json.dumps(manifest, ensure_ascii=False), flush=True)
    return frame, manifest
