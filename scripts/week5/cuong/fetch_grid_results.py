"""Fetch only version-1 BERT and B2 RoBERTa dev artifacts needed for week 5.

This retriever is intentionally limited to historical NN504/PV231 artifacts;
it is not the data builder or a retriever for canonical NN505/PV236 runs.
Sources were discovered in origin/mdat/week6, handoff/week7/dat.md.
No notebook, checkpoint or original multi-GB model ZIP is downloaded.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import io
import json
from pathlib import Path
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile

SOURCES = [('minhdat27/nn-b1-output', 'nn', 'B1'),
           ('minhdat27/nn-b2-output', 'nn', 'B2'),
           ('jamel27/pv-b1-output', 'pv', 'B1'),
           ('jamel27/pv-b2-output', 'pv', 'B2')]
MEMBERS = ['run_metadata.json', 'metrics.json', 'predictions.tsv',
           'error_analysis.tsv', 'target_statistics.tsv', 'error_groups.tsv',
           'training_history.csv', 'split_manifest.json']


def digest(data):
    return hashlib.sha256(data).hexdigest()


def small_file(ref, name, cache):
    target = cache/ref.replace('/', '__')/'v1'/name
    if target.exists():
        return target.read_bytes()
    url = (f'https://www.kaggle.com/api/v1/datasets/download/{ref}/'
           f'{urllib.parse.quote(name, safe="")}?datasetVersionNumber=1')
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=30) as response:
                data = response.read(2_000_001)
            break
        except (urllib.error.URLError, TimeoutError):
            if attempt == 2:
                raise
            time.sleep(attempt + 1)
    if len(data) > 2_000_000:
        raise ValueError('Small artifact exceeds 2 MB')
    if data.startswith(b'PK'):
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            files = [n for n in archive.namelist() if not n.endswith('/')]
            if (len(files) != 1 or archive.getinfo(files[0]).file_size > 2_000_000
                    or archive.testzip() is not None):
                raise ValueError('Unexpected or corrupt download wrapper')
            data = archive.read(files[0])
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return data


def check_member(data, expected):
    if len(data) != expected['bytes'] or digest(data) != expected['sha256']:
        raise ValueError('Downloaded member differs from original CONTENTS inventory')


def check_split_membership(meta, manifest):
    actual = meta.get('actual_split_ids', {})
    if set(actual) != {'train', 'dev'}:
        raise ValueError('Expected only train/dev metadata partitions')
    for split in ['train', 'dev']:
        ids = list(map(str, actual[split]))
        expected = list(map(str, manifest['partitions'][split]))
        if len(ids) != len(set(ids)) or len(ids) != len(expected) or set(ids) != set(expected):
            raise ValueError('Metadata '+split+' IDs differ from frozen manifest')


def fetch_run(job, root):
    ref, task, model, family, seed = job
    tag = f'{task.upper()}_{family}_{model}_seed{seed}_full'
    cache = root/'members'
    contents_bytes = small_file(ref, tag+'/CONTENTS.json', cache)
    contents = json.loads(contents_bytes)
    identity = contents['identity']
    if any(identity.get(k) != value for k, value in
           [('task', task), ('model', model), ('family', family), ('seed', seed)]):
        raise ValueError('Dataset run identity differs from requested run')
    inventory = {item['name']: item for item in contents['files']}
    files, records = {}, []
    for member in MEMBERS:
        remote = 'dev/'+member
        if remote not in inventory and member == 'split_manifest.json':
            remote = member
        data = small_file(ref, tag+'/'+remote, cache)
        check_member(data, inventory[remote])
        files[member] = data
        records.append(dict(name=remote, bytes=len(data), sha256=digest(data)))
    meta = json.loads(files['run_metadata.json'])
    config = meta['config']
    if (meta['task'], meta['model'], meta['seed']) != (task, model, seed):
        raise ValueError('Dev metadata identity mismatch')
    if config.get('smoke') is not False or set(meta['actual_split_ids']) != {'train', 'dev'}:
        raise ValueError('Expected full run with no test loaded')
    expected_backbone = {'BERT': 'bert-base-uncased', 'RoBERTa': 'FacebookAI/roberta-base'}[family]
    if config['backbone'] != expected_backbone:
        raise ValueError('Unexpected backbone')
    manifest = json.loads(files['split_manifest.json'])
    check_split_membership(meta, manifest)
    if manifest['task'] != task or len(manifest['partitions']['dev']) != {'nn': 504, 'pv': 231}[task]:
        raise ValueError('Unexpected frozen split')
    # A local results-only ZIP preserves original member bytes, not the model ZIP.
    packed = io.BytesIO()
    with zipfile.ZipFile(packed, 'w', zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(files):
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, files[name])
    path = root/'bundles'/(tag+'_results.zip')
    path.parent.mkdir(parents=True, exist_ok=True)
    data = packed.getvalue()
    if path.exists() and path.read_bytes() != data:
        raise ValueError('Existing local bundle differs; refusing overwrite')
    path.write_bytes(data)
    return dict(dataset=ref, version=1, tag=tag, task=task, model=model,
        family=family, seed=seed, local_bundle=path.relative_to(root).as_posix(),
        local_bundle_bytes=len(data), local_bundle_sha256=digest(data),
        contents_sha256=digest(contents_bytes), members=records,
        small_members_match_inventory=True, model_weights_downloaded=False,
        original_model_zip_independently_verified=False, gpu_run_executed=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    jobs = [(ref, task, model, family, seed) for ref, task, model in SOURCES
            for family in (['BERT'] if model == 'B1' else ['BERT', 'RoBERTa'])
            for seed in [42, 43, 44]]
    runs = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(fetch_run, job, args.output) for job in jobs]
        for future in as_completed(futures):
            run = future.result(); runs.append(run)
            print('Verified:', run['tag'], flush=True)
    runs.sort(key=lambda r: (r['task'], r['model'], r['family'], r['seed']))
    evidence = dict(retrieved_on='2026-12-16', discovery='origin/mdat/week6:handoff/week7/dat.md',
        scope='version-1 small dev files and CONTENTS inventory; no weights or model-ZIP audit', runs=runs)
    (args.output/'DOWNLOAD.json').write_text(json.dumps(evidence, indent=2)+'\n')


if __name__ == '__main__':
    main()
