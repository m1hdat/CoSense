"""Week 8 final-run gates and evidence; embedded in standalone notebooks."""
import copy
import csv
import gc
import hashlib
import json
import shutil
import time
import zipfile
from pathlib import Path

BACKBONES = {
    'nn': ('DeBERTaV3', 'microsoft/deberta-v3-base', '8ccc9b6f36199bec6961081d44eb72fb3f7353f3'),
    'pv': ('BERT', 'bert-base-uncased', '86b5e0934494bd15c9632b12f734a8a67f723594'),
}
PARAMS = dict(lr=2e-5, batch_size=8, accumulation=2, epochs=8, patience=2,
              max_length=128, layer=-1, fallback='expression')
DATASETS = {
    'nn': dict(rows=3490, train=2479, dev=504, test=507,
               manifest='96296ff399e9c3cd6e23fd80837e1a2ddd0c2c9afb64ecd95e4015e470c6aa1b'),
    'pv': dict(rows=1567, train=1100, dev=231, test=236,
               manifest='994eb85304b12feea9c465bfffa36ba7e33d0d93bd10d61d0f4698d3322cf2fa'),
}


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def final_identity(task, variant, config, manifest):
    if task not in BACKBONES or variant not in ('B1', 'B2'):
        raise ValueError('Expected NN/PV and B1/B2.')
    family, backbone, revision = BACKBONES[task]
    if config.get('seed') != 44 or config.get('smoke') is not False or config.get('allow_cpu') is not False:
        raise ValueError('Final runs require seed44, smoke=False and CUDA training.')
    if (config.get('backbone'), config.get('revision')) != (backbone, revision):
        raise ValueError('Backbone/revision differs from the approved final recipe.')
    if any(config.get(k) != v for k, v in PARAMS.items()):
        raise ValueError('Training parameters differ from the approved final recipe.')
    if manifest.get('task') != task or manifest.get('seed') != 42:
        raise ValueError('Wrong task or split seed.')
    expected = DATASETS[task]
    if canonical_hash(manifest) != expected['manifest']:
        raise ValueError('Frozen manifest differs from the approved 504/231 split.')
    if {s: len(v) for s, v in manifest['partitions'].items()} != {s: expected[s] for s in ('train', 'dev', 'test')}:
        raise ValueError('Frozen partition sizes differ.')
    return dict(version=1, purpose='week8_final', task=task, model=variant, family=family,
                seed=44, config=copy.deepcopy(config), manifest_sha256=canonical_hash(manifest),
                evaluate_local_test=True, refit=False, checkpoint_metric='dev_spearman')


def require_new_run(run_root, output_root, min_free_gib=14):
    run_root, output_root = Path(run_root), Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    if not run_root.resolve().is_relative_to(output_root.resolve()) or run_root.resolve() == output_root.resolve():
        raise ValueError('Run must be inside its output root.')
    if run_root.exists() and any(run_root.iterdir()):
        raise ValueError('Existing run preserved. Do not Run All twice; use the export-only cells or a new session.')
    free = shutil.disk_usage(output_root).free / 1024**3
    if free < min_free_gib:
        raise OSError(f'Only {free:.1f} GiB free; need {min_free_gib} GiB before training. Do not change the recipe.')
    print(f'DISK_GATE_PASS: {free:.1f} GiB free')


def validate_final_results(run_root, identity, read_bundle_fn):
    """Require actual dev/test coverage; flags alone cannot certify test evaluation."""
    run_root = Path(run_root)
    root_meta = json.loads((run_root / 'run_metadata.json').read_text(encoding='utf-8'))
    task = identity['task']
    if root_meta['config'] != identity['config']:
        raise ValueError('Checkpoint config differs from final run identity.')
    actual = root_meta.get('actual_split_ids', {})
    manifest = json.loads((run_root / 'split_manifest.json').read_text(encoding='utf-8'))
    if canonical_hash(manifest) != identity['manifest_sha256']:
        raise ValueError('Checkpoint split differs from final identity.')
    tables = []
    for split in ('dev', 'test'):
        meta, metrics, frame = read_bundle_fn(run_root / split / 'results_bundle.zip')
        if (meta['task'], meta['model'], meta['seed']) != (task, identity['model'], 44) or meta['config'] != identity['config']:
            raise ValueError(f'{split} results identity/config differs.')
        expected = manifest['partitions'][split]
        if set(actual.get(split, [])) != set(expected) or len(actual.get(split, [])) != len(expected):
            raise ValueError(f'Metadata does not prove full {split} evaluation.')
        # Training preserves source TSV order, which need not be manifest order.
        ids = frame['context_id'].astype(str).tolist()
        if len(ids) != len(expected) or len(set(ids)) != len(ids) or set(ids) != set(expected):
            raise ValueError(f'{split} prediction coverage differs.')
        if set(frame['split']) != {split}:
            raise ValueError(f'Wrong split labels in {split} predictions.')
        values = frame[['pred_' + label for label in SCHEMAS[task]['labels']]].to_numpy(float)
        if not np.isfinite(values).all():
            raise ValueError('Non-finite predictions.')
        for label, values in metrics['outputs'].items():
            tables.append(dict(task=task, family=identity['family'], model=identity['model'], seed=44,
                               split=split, output=label, rows=values['n_valid'],
                               spearman=values['spearman']['value'], rmse=values['rmse'],
                               delta_mae=values['delta_mae_macro']))
    return tables


def replay_final_dev(run_root, records, manifest, identity, predict_fn, compare_fn, reference_path=None):
    """Reload best.pt and infer on feature-only dev records; never score test again."""
    task = identity['task']
    dev_ids = set(manifest['partitions']['dev'])
    features = []
    for record in records:
        if record['context_id'] in dev_ids:
            feature = copy.deepcopy(record)
            feature['labels'] = [None] * len(SCHEMAS[task]['labels'])
            feature['annotation_std'] = [None] * len(SCHEMAS[task]['std'])
            features.append(feature)
    reference_path = Path(reference_path) if reference_path is not None else Path(run_root) / 'dev/predictions.tsv'
    reference = pd.read_csv(reference_path, sep='\t', dtype={'context_id': str})
    frame, meta = predict_fn(run_root, features)
    if (meta['task'], meta['model'], meta['seed'], meta['config']) != (task, identity['model'], 44, identity['config']):
        raise ValueError('Reloaded checkpoint identity differs.')
    proof = compare_fn(frame, reference, SCHEMAS[task]['labels'])
    proof.update(checkpoint_reloaded=True, feature_only_input=True, test_metrics_computed=False)
    atomic_json(Path(run_root) / 'DEV_REPLAY_VERIFICATION.json', proof)
    print('DEV_REPLAY_PASS:', json.dumps(proof))
    return proof


def verify_final_archive(path, identity):
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        required = {'best.pt', 'config.json', 'run_metadata.json', 'split_manifest.json',
                    'tokenizer/tokenizer_config.json', 'encoder_config/config.json',
                    'dev/results_bundle.zip', 'test/results_bundle.zip',
                    'FINAL_RUN.json', 'DEV_REPLAY_VERIFICATION.json', 'CONTENTS.json'}
        if len(names) != len(set(names)) or not required.issubset(names):
            raise ValueError('Archive lacks required final-run artifacts or has duplicate members.')
        if any(Path(n).is_absolute() or '..' in Path(n).parts or '\\' in n or n.startswith('/') or
               Path(n).name in ('resume.pt', 'resume.tmp') or n.endswith('.tmp') for n in names):
            raise ValueError('Unsafe or optimizer file in final archive.')
        inventory = json.loads(archive.read('CONTENTS.json'))
        if inventory['identity'] != identity or json.loads(archive.read('FINAL_RUN.json')) != identity:
            raise ValueError('Final archive identity differs.')
        entries = inventory['files']
        if len(entries) != len(names) - 1 or {x['name'] for x in entries} != set(names) - {'CONTENTS.json'}:
            raise ValueError('Inventory coverage differs.')
        for item in entries:
            h = hashlib.sha256()
            with archive.open(item['name']) as stream:
                for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                    h.update(chunk)
            if archive.getinfo(item['name']).file_size != item['bytes'] or h.hexdigest() != item['sha256']:
                raise ValueError('Final archive member integrity failed.')
    return inventory


def export_final_run(run_root, publish_root, identity, summary, replay_proof, elapsed_seconds):
    run_root, publish_root = Path(run_root), Path(publish_root)
    if publish_root.resolve().is_relative_to(run_root.resolve()):
        raise ValueError('Publish outside the run folder.')
    if not replay_proof.get('matches_four_decimals') or not replay_proof.get('fallback_matches'):
        raise ValueError('Dev replay must pass before final export.')
    tag = f"{identity['task'].upper()}_{identity['family']}_{identity['model']}_seed44_FINAL"
    marker = publish_root / f'{tag}_READY.json'
    marker.unlink(missing_ok=True)
    pd.DataFrame(summary).to_csv(run_root / 'FINAL_METRICS.csv', index=False)
    atomic_json(run_root / 'FINAL_RUN.json', identity)
    paths = sorted(p for p in run_root.rglob('*') if p.is_file() and p.name not in ('resume.pt', 'CONTENTS.json')
                   and not p.name.endswith('.tmp'))
    if any(p.is_symlink() or not p.resolve().is_relative_to(run_root.resolve()) for p in paths):
        raise ValueError('Refuse symlink or escaping run file.')
    inventory = dict(identity=identity, contains_resume=False,
                     files=[dict(name=p.relative_to(run_root).as_posix(), bytes=p.stat().st_size, sha256=file_hash(p)) for p in paths])
    model_zip = publish_root / f'{tag}_model.zip'
    temporary = model_zip.with_suffix('.zip.tmp')
    try:
        with zipfile.ZipFile(temporary, 'w', allowZip64=True) as archive:
            for path in paths:
                archive.write(path, path.relative_to(run_root).as_posix(),
                              compress_type=zipfile.ZIP_STORED if path.suffix in ('.pt', '.zip') else zipfile.ZIP_DEFLATED)
            archive.writestr('CONTENTS.json', json.dumps(inventory), compress_type=zipfile.ZIP_DEFLATED)
        verify_final_archive(temporary, identity)
        temporary.replace(model_zip)
    finally:
        temporary.unlink(missing_ok=True)
    outputs = [model_zip]
    for split in ('dev', 'test'):
        destination = publish_root / f'{tag}_{split}_results.zip'
        temp = destination.with_suffix('.zip.tmp')
        shutil.copyfile(run_root / split / 'results_bundle.zip', temp)
        temp.replace(destination)
        outputs.append(destination)
    metadata = json.loads((run_root / 'run_metadata.json').read_text(encoding='utf-8'))
    ready = dict(status='FINAL_RUN_READY', identity=identity, dev_replay=replay_proof,
                 internal_test_verified=True, official_test_scored=False,
                 elapsed_seconds=elapsed_seconds, environment={k: metadata.get(k) for k in ('device', 'packages', 'python')},
                 saved_version_url=None, note='Fill immutable Kaggle saved-version URL after Save Version completes.',
                 files=[dict(name=p.name, bytes=p.stat().st_size, sha256=file_hash(p)) for p in outputs])
    atomic_json(marker, ready)
    return marker, ready
