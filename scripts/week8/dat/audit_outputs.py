"""Audit small, version-pinned final-run files without downloading model weights."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import sys
import urllib.parse
import urllib.request
import zipfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts/week6/dat'))
from compartment.data import load_records, SCHEMAS
from compartment.metrics import evaluate
from compartment.splits import validate_splits
from check_smoke_outputs import compare_metrics
from final_runtime import canonical_hash, final_identity

SOURCES = [('minhdat27/nn-b1-deberta-seed44-output', 'nn', 'B1'),
           ('minhdat27/nn-b2-deberta-seed44', 'nn', 'B2'),
           ('jamel27/pv-b1-bert-seed44', 'pv', 'B1'),
           ('jamel27/pv-b2-bert-seed44', 'pv', 'B2')]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def request(url):
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=25) as response:
                data = response.read(2_000_001)
            require(len(data) <= 2_000_000, 'Small-file request exceeds 2 MB')
            return data
        except Exception:
            if attempt == 2:
                raise


def fetch_file(ref, version, name, cache):
    target = cache / ref.replace('/', '__') / f'v{version}' / name
    if target.is_file():
        return target.read_bytes()
    url = f'https://www.kaggle.com/api/v1/datasets/download/{ref}/{urllib.parse.quote(name, safe="")}?datasetVersionNumber={version}'
    data = request(url)
    if data.startswith(b'PK'):
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            members = [n for n in archive.namelist() if not n.endswith('/')]
            require(len(members) == 1 and archive.getinfo(members[0]).file_size <= 2_000_000, 'Unexpected ZIP wrapper')
            require(archive.testzip() is None, 'Wrapper CRC failed')
            data = archive.read(members[0])
    require(not data.lstrip().startswith(b'<'), 'HTML returned instead of a file')
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return data


def audit_source(source, reference_root, cache):
    ref, task, variant = source
    result = dict(dataset=ref, task=task, model=variant, seed=44)
    try:
        # Current metadata is fetched live; individual files are then pinned to that version.
        info = json.loads(request('https://www.kaggle.com/api/v1/datasets/view/' + ref))
        version = info['currentVersionNumber']
        result.update(dataset_version=version, dataset_bytes=info['totalBytes'])
        files, token = [], None
        while True:
            params = dict(pageSize=100)
            if token:
                params['pageToken'] = token
            listing = json.loads(request('https://www.kaggle.com/api/v1/datasets/list/' + ref + '?' + urllib.parse.urlencode(params)))
            files.extend(listing['datasetFiles'])
            token = listing.get('nextPageToken')
            if not token:
                break
        file_map = {item['name']: item['totalBytes'] for item in files}
        ready_name = next(name for name in file_map if name.endswith('_FINAL_READY.json'))
        tag = ready_name.removesuffix('_READY.json')
        prefix = tag + '_model/'
        names = ['CONTENTS.json', 'FINAL_RUN.json', 'DEV_REPLAY_VERIFICATION.json', 'config.json',
                 'run_metadata.json', 'split_manifest.json', 'FINAL_METRICS.csv']
        names += [f'{split}/{name}' for split in ('dev', 'test') for name in
                  ('run_metadata.json', 'metrics.json', 'predictions.tsv', 'training_history.csv')]
        with ThreadPoolExecutor(max_workers=4) as pool:
            payloads = list(pool.map(lambda name: fetch_file(ref, version, prefix + name, cache), names))
        payload = dict(zip(names, payloads))
        ready = json.loads(fetch_file(ref, version, ready_name, cache))
        require(ready['status'] == 'FINAL_RUN_READY' and ready['internal_test_verified'] is True, 'Missing final READY/test status')
        manifest = json.loads(payload['split_manifest.json'])
        records = load_records(reference_root / f'en-{task}-train.tsv', task)
        reference_manifest = json.loads((reference_root / f'split_manifest_{task}.json').read_text(encoding='utf-8-sig'))
        require(manifest == reference_manifest, 'Frozen reference manifest differs')
        validate_splits(records, manifest)
        identity = final_identity(task, variant, ready['identity']['config'], manifest)
        require(ready['identity'] == identity == json.loads(payload['FINAL_RUN.json']), 'Final identity differs')
        inventory = json.loads(payload['CONTENTS.json'])
        require(inventory['identity'] == identity and inventory.get('contains_resume') is False, 'Archive identity or optimizer exclusion differs')
        entries = {item['name']: item for item in inventory['files']}
        require(not any(Path(name).name == 'resume.pt' for name in entries), 'Optimizer present in model inventory')
        for name, data in payload.items():
            if name == 'CONTENTS.json':
                continue
            require(len(data) == entries[name]['bytes'] and hashlib.sha256(data).hexdigest() == entries[name]['sha256'], 'Small-file inventory mismatch: ' + name)
        for name in ('best.pt', 'tokenizer/tokenizer.json', 'tokenizer/tokenizer_config.json', 'encoder_config/config.json'):
            require(name in entries and file_map.get(prefix + name) == entries[name]['bytes'], 'Model/tokenizer/config listing differs: ' + name)
        top = json.loads(payload['run_metadata.json'])
        require(top['config'] == identity['config'] == json.loads(payload['config.json']), 'Checkpoint config differs')
        rows = []
        reference_ids = {}
        for split in ('train', 'dev', 'test'):
            reference_ids[split] = [r['context_id'] for r in records if r['context_id'] in set(manifest['partitions'][split])]
            require(top['actual_split_ids'][split] == reference_ids[split], 'Full checkpoint coverage/order differs')
        for split in ('dev', 'test'):
            meta = json.loads(payload[f'{split}/run_metadata.json'])
            require((meta['task'], meta['model'], meta['seed']) == (task, variant, 44), 'Split identity differs')
            require(meta['config'] == top['config'] and meta['actual_split_ids'] == top['actual_split_ids'], 'Split metadata/config differs')
            frame = pd.read_csv(io.BytesIO(payload[f'{split}/predictions.tsv']), sep='\t', dtype={'context_id': str})
            require(frame.context_id.tolist() == reference_ids[split] and not frame.context_id.duplicated().any(), 'Prediction ID/order differs')
            require(set(frame['split']) == {split} and set(frame['task']) == {task} and set(frame['model']) == {variant} and set(frame['seed']) == {44}, 'Prediction identity differs')
            subset = [r for r in records if r['context_id'] in set(reference_ids[split])]
            require(frame['context'].tolist() == [r['context'] for r in subset], 'Source contexts differ')
            for j, label in enumerate(SCHEMAS[task]['labels']):
                require(np.isfinite(frame['pred_' + label]).all(), 'Non-finite predictions')
                require(np.allclose(frame['gold_' + label], [r['labels'][j] for r in subset], equal_nan=True), 'Gold labels differ')
            computed, _ = evaluate(frame, task)
            compare_metrics(computed, json.loads(payload[f'{split}/metrics.json']))
            history = pd.read_csv(io.BytesIO(payload[f'{split}/training_history.csv']))
            require(1 <= len(history) <= 8 and meta['best_epoch'] in history['epoch'].tolist(), 'Selected epoch/history invalid')
            for label, metrics in computed['outputs'].items():
                rows.append(dict(task=task, model=variant, seed=44, split=split, output=label,
                                 rows=len(frame), spearman=metrics['spearman']['value'], rmse=metrics['rmse']))
            if split == 'dev':
                fallback_count = int(frame['fallback_reason'].fillna('').astype(str).str.len().gt(0).sum())
        replay = json.loads(payload['DEV_REPLAY_VERIFICATION.json'])
        require(replay == ready['dev_replay'], 'READY and replay evidence differ')
        require(all(replay.get(key) is True for key in ('matches_four_decimals', 'fallback_matches', 'checkpoint_reloaded', 'feature_only_input')), 'Missing successful checkpoint replay evidence')
        require(replay['rows'] == len(reference_ids['dev']) and replay['fallback_rows'] == fallback_count, 'Replay row/fallback count differs')
        require(replay['test_metrics_computed'] is False, 'Replay must not score test')
        result.update(status='PASS_SMALL_FILE_AUDIT', metrics=rows, gpu=top['device'],
                      elapsed_seconds=ready['elapsed_seconds'], environment=ready['environment'],
                      replay=replay, original_model_archive_bytes=next(f['bytes'] for f in ready['files'] if f['name'].endswith('_model.zip')),
                      saved_version_url=ready.get('saved_version_url'), metadata_source_match=True,
                      small_member_inventory_verified=True, independent_dev_test_metrics_recomputed=True,
                      checkpoint_present_by_file_listing=True, weights_downloaded=False,
                      independent_checkpoint_reload_after_dataset_transfer=False,
                      working_resume_files=[name for name in file_map if name.endswith('/resume.pt')],
                      source_small_bytes=sum(len(data) for data in payload.values()))
        # Refuse a version change during a paginated listing/audit.
        latest = json.loads(request('https://www.kaggle.com/api/v1/datasets/view/' + ref))
        require(latest['currentVersionNumber'] == version, 'Dataset changed during audit; rerun')
    except Exception as error:
        result.update(status='BLOCKED_OR_FAILED', error_type=type(error).__name__, error=str(error))
    print(result['status'], ref, result.get('error', ''), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--reference-root', type=Path, required=True)
    parser.add_argument('--cache', type=Path, default=ROOT / '.cache/week8_output_audit')
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda source: audit_source(source, args.reference_root, args.cache), SOURCES))
    out = Path(__file__).parent
    evidence = dict(audited_at=datetime.now(timezone.utc).isoformat(),
                    scope='Version-pinned small members, source identity, metric recomputation and exported replay evidence; no weights downloaded or independent inference executed.',
                    passed=sum(r['status'] == 'PASS_SMALL_FILE_AUDIT' for r in results), total=4, runs=results)
    (out / 'OUTPUT_AUDIT.json').write_text(json.dumps(evidence, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    pd.DataFrame([row for result in results if result['status'] == 'PASS_SMALL_FILE_AUDIT' for row in result['metrics']]).to_csv(out / 'FINAL_RUN_METRICS.csv', index=False)
    print('AUDIT_SUMMARY:', evidence['passed'], '/4; no model weights downloaded or fresh inference claimed.')


if __name__ == '__main__':
    main()
