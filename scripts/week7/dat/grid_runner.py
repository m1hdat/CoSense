"""Full dev-only 3-backbone x 3-seed runner, embedded in standalone notebooks."""
import copy
import gc
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

GRID_BACKBONES = {
    'BERT': ('bert-base-uncased', '86b5e0934494bd15c9632b12f734a8a67f723594'),
    'RoBERTa': ('FacebookAI/roberta-base', 'e2da8e2f811d1448a5b465c236feacd80ffbac7b'),
    'DeBERTaV3': ('microsoft/deberta-v3-base', '8ccc9b6f36199bec6961081d44eb72fb3f7353f3'),
}
GRID_PARAMS = dict(lr=2e-5, batch_size=8, accumulation=2, epochs=8, patience=2,
                   max_length=128, layer=-1, fallback='expression')
REQUIRED_GRID_FILES = {'best.pt', 'config.json', 'run_metadata.json', 'split_manifest.json',
                       'data_provenance.json', 'encoder_config/config.json', 'tokenizer/tokenizer_config.json', 'tokenizer/tokenizer.json',
                       'dev/results_bundle.zip', 'dev/predictions.tsv', 'dev/metrics.json',
                       'dev/run_metadata.json', 'GRID_JOB.json'}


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
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    temporary.replace(path)


def validate_grid_config(value):
    if value.get('mode') != 'full_backbone_grid' or value.get('status') != 'ready':
        raise ValueError('Use the new ready full_backbone_grid recipe_final.json, not the old pending template.')
    if value.get('smoke') is not False or value.get('evaluate_local_test') is not False:
        raise ValueError('This experiment runs full train/dev only; smoke and test evaluation must be false.')
    if value.get('seeds') != [42,43,44] or value.get('params') != GRID_PARAMS:
        raise ValueError('Expected seeds42/43/44 and the fixed comparison training parameters.')
    if value.get('split_seed') != 42 or value.get('refit') is not False or value.get('checkpoint_metric') != 'dev_spearman':
        raise ValueError('Keep split42, no refit, and dev-Spearman checkpoint selection.')
    items = value.get('backbones', [])
    if [i.get('family') for i in items] != list(GRID_BACKBONES):
        raise ValueError('Expected BERT, RoBERTa and DeBERTaV3 in that order.')
    for item in items:
        if (item.get('backbone'), item.get('revision')) != GRID_BACKBONES[item['family']]:
            raise ValueError('Backbone model/revision differs from the pinned experiment.')
    for task in ('nn','pv'):
        data = value.get('tasks', {}).get(task, {})
        if not isinstance(data.get('manifest_sha256'), str) or len(data['manifest_sha256']) != 64:
            raise ValueError('Missing frozen dataset identity.')
    return value


def load_grid_config(data_root, embedded, config_path=None):
    if config_path is not None:
        paths = [Path(config_path)]
    else:
        paths = sorted(Path(data_root).rglob('recipe_final.json'))
    if len(paths) > 1:
        raise ValueError('Multiple recipe_final.json files: set CONFIG_PATH explicitly.')
    if paths:
        value = json.loads(paths[0].read_text(encoding='utf-8-sig'))
        origin = paths[0].as_posix()
    else:
        value, origin = copy.deepcopy(embedded), 'embedded identical configuration'
    validate_grid_config(value)
    print('GRID_CONFIG:', origin, '3 backbones x 3 seeds; FULL; internal test CLOSED')
    return value


def validate_grid_dataset(config, task, records, manifest):
    validate_grid_config(config)
    item = config['tasks'][task]
    if manifest.get('seed') != 42 or manifest.get('protocol') == 'paired_seen_unseen':
        raise ValueError('Use the original primary frozen split42.')
    if canonical_hash(manifest) != item['manifest_sha256']:
        raise ValueError('Dataset manifest differs from the pinned 504/231 experiment.')
    if len(records) != item['rows'] or len(manifest['partitions']['dev']) != item['dev_rows']:
        raise ValueError('Dataset coverage differs from the pinned experiment.')


def make_grid_jobs(config, task, variant, manifest):
    if task not in ('nn','pv') or variant not in ('B1','B2'):
        raise ValueError('Expected NN/PV and B1/B2.')
    jobs = []
    for item in config['backbones']:
        for seed in config['seeds']:
            cfg = dict(config['params'], backbone=item['backbone'], revision=item['revision'], seed=seed,
                       smoke=False, allow_cpu=False, log_every_batches=20)
            identity = dict(format_version=1, purpose='week7_full_dev_grid', task=task, model=variant,
                            family=item['family'], seed=seed, config=cfg, manifest_sha256=canonical_hash(manifest),
                            evaluate_local_test=False, refit=False)
            jobs.append(dict(tag=f"{task.upper()}_{item['family']}_{variant}_seed{seed}_full", identity=identity, config=cfg))
    return jobs


def verify_grid_archive(path, expected_identity):
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)) or 'CONTENTS.json' not in names:
            raise ValueError('Duplicate archive members or missing inventory.')
        if any(n.startswith('test/') or n in ('resume.pt','resume.tmp') or n.endswith('.tmp') or '..' in Path(n).parts or n.startswith('/') for n in names):
            raise ValueError('Unexpected test/resume/unsafe archive member.')
        if not REQUIRED_GRID_FILES.issubset(names):
            raise ValueError('Archive lacks checkpoint, tokenizer/config or dev results.')
        inventory = json.loads(archive.read('CONTENTS.json'))
        if inventory['identity'] != expected_identity or json.loads(archive.read('GRID_JOB.json')) != expected_identity:
            raise ValueError('Archive identity differs from this task/backbone/seed/split/config.')
        root_meta = json.loads(archive.read('run_metadata.json'))
        if root_meta['config'] != expected_identity['config'] or json.loads(archive.read('config.json')) != expected_identity['config']:
            raise ValueError('Archived checkpoint config differs from queue identity.')
        if (root_meta['task'],root_meta['model'],root_meta['seed']) != (expected_identity['task'],expected_identity['model'],expected_identity['seed']):
            raise ValueError('Archived checkpoint task/model/seed differs.')
        if canonical_hash(json.loads(archive.read('split_manifest.json'))) != expected_identity['manifest_sha256']:
            raise ValueError('Archived checkpoint split differs.')
        entries = inventory['files']
        if len(entries) != len(names)-1 or {i['name'] for i in entries} != set(names)-{'CONTENTS.json'}:
            raise ValueError('Archive inventory coverage differs.')
        for item in entries:
            if archive.getinfo(item['name']).file_size != item['bytes']:
                raise ValueError('Archive member size differs.')
            h = hashlib.sha256()
            with archive.open(item['name']) as stream:
                for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                    h.update(chunk)
            if h.hexdigest() != item['sha256']:
                raise ValueError('Archive member checksum differs.')
        return inventory


def pack_grid_run(run_root, destination, identity, metrics):
    run_root, destination = Path(run_root), Path(destination)
    paths = sorted(p for p in run_root.rglob('*') if p.is_file()
                   and p.name not in ('resume.pt','resume.tmp','CONTENTS.json') and not p.name.endswith('.tmp')
                   and p.relative_to(run_root).parts[0] != 'test')
    if (run_root/'test').exists():
        raise ValueError('Internal test output exists in a dev-only experiment.')
    for path in paths:
        if path.is_symlink() or not path.resolve().is_relative_to(run_root.resolve()):
            raise ValueError('Refuse symlink or escaping run path.')
    names = {p.relative_to(run_root).as_posix() for p in paths}
    if not REQUIRED_GRID_FILES.issubset(names) or any(p.stat().st_size == 0 for p in paths):
        raise ValueError('Run is incomplete; refusing to publish a checkpoint ZIP.')
    inventory = dict(format_version=1, status='OUTPUTS_READY', identity=identity, metrics=metrics,
                     contains_resume=False, checkpoint_inference_tested=False,
                     files=[dict(name=p.relative_to(run_root).as_posix(),bytes=p.stat().st_size,sha256=file_hash(p)) for p in paths])
    temporary = destination.with_suffix('.zip.tmp')
    try:
        with zipfile.ZipFile(temporary, 'w', allowZip64=True) as archive:
            for path in paths:
                archive.write(path, path.relative_to(run_root).as_posix(),
                              compress_type=zipfile.ZIP_STORED if path.suffix in ('.pt','.zip') else zipfile.ZIP_DEFLATED)
            archive.writestr('CONTENTS.json', json.dumps(inventory,indent=2), compress_type=zipfile.ZIP_DEFLATED)
        verify_grid_archive(temporary, identity)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return inventory


def remove_owned_run(run_root, scratch_root, identity):
    run_root, scratch_root = Path(run_root), Path(scratch_root)
    resolved = run_root.resolve()
    if run_root.is_symlink() or resolved == scratch_root.resolve() or not resolved.is_relative_to(scratch_root.resolve()):
        raise ValueError('Cleanup target is outside the owned scratch directory.')
    marker = run_root/'GRID_JOB.json'
    if not marker.is_file() or json.loads(marker.read_text(encoding='utf-8')) != identity:
        raise ValueError('Refuse cleanup of an unowned or different run.')
    shutil.rmtree(run_root)


def execute_grid(config, task, variant, records, manifest, provenance, output_root,
                 train_fn, read_bundle_fn, release_fn=None, min_free_bytes=6*1024**3):
    validate_grid_dataset(config, task, records, manifest)
    output_root = Path(output_root)
    output_root.mkdir(parents=True,exist_ok=True)
    scratch = output_root/'.week7_scratch'
    scratch.mkdir(exist_ok=True)
    jobs = make_grid_jobs(config,task,variant,manifest)
    queue_path = output_root/f'{task.upper()}_{variant}_QUEUE_STATUS.json'
    states = []
    for job in jobs:
        identity, cfg = job['identity'], job['config']
        archive = output_root/(job['tag']+'.zip')
        run_root = scratch/job['tag']
        if archive.is_file():
            try:
                inventory = verify_grid_archive(archive,identity)
            except Exception as error:
                atomic_json(queue_path,dict(status='FAILED',task=task,model=variant,completed=states,
                                            active=job['tag'],error_type=type(error).__name__,total=9))
                raise
            print('REUSE verified output:', archive.name, flush=True)
            if run_root.exists():
                remove_owned_run(run_root,scratch,identity)
        else:
            if run_root.exists() and any(run_root.iterdir()):
                raise ValueError(f'Partial run preserved: {run_root}. Start a fresh session or recover explicitly; no automatic overwrite/resume.')
            if shutil.disk_usage(output_root).free < min_free_bytes:
                raise OSError('Insufficient working disk; completed ZIPs are preserved. Free space or continue in a new session with those ZIPs.')
            run_root.mkdir(parents=True,exist_ok=True)
            atomic_json(run_root/'GRID_JOB.json',identity)
            atomic_json(run_root/'data_provenance.json',provenance)
            atomic_json(queue_path,dict(status='RUNNING',task=task,model=variant,completed=states,active=job['tag'],total=9))
            model = tokenizer = metadata = None
            try:
                print('FULL RUN:',job['tag'],flush=True)
                model,tokenizer,metadata = train_fn(records,manifest,copy.deepcopy(cfg),variant,run_root,resume=None,evaluate_test=False)
                meta,metrics,frame = read_bundle_fn(run_root/'dev/results_bundle.zip')
                expected_ids = [r['context_id'] for r in records if r['context_id'] in set(manifest['partitions']['dev'])]
                if frame['context_id'].astype(str).tolist() != expected_ids or meta['config'] != cfg:
                    raise ValueError('Full dev coverage or config differs before export.')
                if (meta['task'],meta['model'],meta['seed']) != (task,variant,cfg['seed']) or set(meta['actual_split_ids']) != {'train','dev'}:
                    raise ValueError('Wrong run identity or test loaded.')
                for split in ('train','dev'):
                    expected_split_ids = [r['context_id'] for r in records if r['context_id'] in set(manifest['partitions'][split])]
                    if meta['actual_split_ids'][split] != expected_split_ids:
                        raise ValueError('Full run has truncated or different train/dev membership.')
                import numpy as np
                prediction_columns = [c for c in frame if c.startswith('pred_')]
                if len(prediction_columns) != (2 if task=='nn' else 1):
                    raise ValueError('Wrong prediction output count.')
                for name in prediction_columns:
                    if not np.isfinite(frame[name].to_numpy(float)).all():
                        raise FloatingPointError('Non-finite dev predictions.')
                inventory = pack_grid_run(run_root,archive,identity,metrics)
            except Exception as error:
                atomic_json(queue_path,dict(status='FAILED',task=task,model=variant,completed=states,active=job['tag'],
                                            error_type=type(error).__name__,total=9))
                raise
            finally:
                del model,tokenizer,metadata
                gc.collect()
                if release_fn is not None:
                    release_fn()
            # Delete only this owned scratch run, after the ZIP passed checksum/CRC validation.
            remove_owned_run(run_root,scratch,identity)
        states.append(dict(tag=job['tag'],file=archive.name,bytes=archive.stat().st_size,sha256=file_hash(archive),
                           family=identity['family'],seed=identity['seed'],metrics=inventory['metrics']))
        atomic_json(queue_path,dict(status='COMPLETE' if len(states)==9 else 'RUNNING',task=task,model=variant,completed=states,total=9))
    import pandas as pd
    rows = [dict(family=s['family'],seed=s['seed'],output=o,spearman=v['spearman']['value'],rmse=v['rmse'],mae=v.get('mae'),file=s['file'])
            for s in states for o,v in s['metrics']['outputs'].items()]
    pd.DataFrame(rows).to_csv(output_root/f'{task.upper()}_{variant}_DEV_SUMMARY.csv',index=False)
    print('ALL_9_FULL_RUNS_READY:',[s['file'] for s in states],flush=True)
    return states
