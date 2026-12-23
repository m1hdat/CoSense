"""Retrieve version-pinned B2 dev members for the user-selected Dat split.

Reuse the verified week5 download cache read-only where possible. No weights,
resume checkpoints, training, or original multi-GB model ZIPs are requested.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/'scripts/week5/cuong'))
from fetch_grid_results import MEMBERS, check_member, check_split_membership, digest, small_file


def fetch_run(job, root, reuse, policy, model='B2'):
    task, family, seed = job
    source = policy['source_datasets'][task]
    ref = source['ref']
    if source['version'] != 1:
        raise ValueError('Retriever supports only explicitly pinned Dataset version1')
    if model not in {'B1', 'B2'}:
        raise ValueError('Expected B1 or B2 dev source')
    tag = f'{task.upper()}_{family}_{model}_seed{seed}_full'
    def read(name):
        relative = Path(ref.replace('/', '__'))/'v1'/name
        existing = reuse/relative if reuse else None
        return existing.read_bytes() if existing is not None and existing.is_file() else small_file(ref, name, root/'members')
    contents_bytes = read(tag+'/CONTENTS.json')
    contents = json.loads(contents_bytes)
    if any(contents['identity'].get(k) != value for k, value in
           [('task', task), ('model', model), ('family', family), ('seed', seed)]):
        raise ValueError('Dataset CONTENTS identity differs from requested slot')
    inventory = {item['name']: item for item in contents['files']}
    files, records = {}, []
    for member in MEMBERS:
        remote = 'dev/'+member
        if remote not in inventory and member == 'split_manifest.json':
            remote = member
        data = read(tag+'/'+remote)
        check_member(data, inventory[remote])
        files[member] = data
        records.append(dict(name=remote, bytes=len(data), sha256=digest(data)))
    meta, manifest = [json.loads(files[name]) for name in ['run_metadata.json', 'split_manifest.json']]
    if (meta['task'], meta['model'], meta['seed']) != (task, model, seed):
        raise ValueError('Dev metadata identity mismatch')
    if meta['config'].get('smoke') is not False or meta['config']['backbone'] != policy['backbones'][family]['name']:
        raise ValueError('Unexpected smoke/backbone config')
    check_split_membership(meta, manifest)
    if manifest['task'] != task or {k: len(v) for k, v in manifest['partitions'].items()} != policy['partitions'][task]:
        raise ValueError('Dataset does not match user-selected split')
    if digest(files['split_manifest.json']) != policy['reference_manifests'][task]:
        raise ValueError('Manifest bytes differ from pinned Dat reference')
    packed = io.BytesIO()
    with zipfile.ZipFile(packed, 'w', zipfile.ZIP_DEFLATED) as archive:
        for name, data in sorted(files.items()):
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, data)
    target = root/'bundles'/(tag+'_results.zip')
    target.parent.mkdir(parents=True, exist_ok=True)
    data = packed.getvalue()
    if target.exists() and target.read_bytes() != data:
        raise ValueError('Existing bundle differs; refusing overwrite')
    target.write_bytes(data)
    return dict(task=task, family=family, seed=seed, dataset=ref, version=1,
        tag=tag, bundle=target.relative_to(root).as_posix(), bytes=len(data), sha256=digest(data),
        contents_sha256=digest(contents_bytes), members=records,
        source_url=f'https://www.kaggle.com/datasets/{ref}/versions/1',
        saved_version_url=None, small_members_match_inventory=True,
        model_weights_downloaded=False, original_zip_bytes_verified=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reuse-members', type=Path)
    parser.add_argument('--protocol', type=Path, default=Path(__file__).with_name('protocol.json'))
    args = parser.parse_args()
    policy = json.loads(args.protocol.read_text())
    jobs = [(task, family, seed) for task in policy['partitions']
            for family in policy['backbones'] for seed in policy['training_seeds']]
    runs = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(fetch_run, job, args.output, args.reuse_members, policy) for job in jobs]
        for future in as_completed(futures):
            run = future.result(); runs.append(run)
            print('Verified source:', run['tag'], flush=True)
    runs.sort(key=lambda r: (r['task'], r['family'], r['seed']))
    args.output.mkdir(parents=True, exist_ok=True)
    inputs = dict(reference_bundles={r['task']: r['bundle'] for r in runs if r['family']=='BERT' and r['seed']==42},
        runs=[dict(task=r['task'], family=r['family'], seed=r['seed'], path=r['bundle'],
                   source_url=r['source_url'], saved_version_url=r['saved_version_url']) for r in runs])
    evidence = dict(version='week6-dat-sources-v1', retrieved_on=datetime.now(timezone.utc).isoformat(),
        protocol=policy['version'], runs=runs, gpu_training_executed=False, test_loaded=False,
        validation_scope='Version1 dev files against original CONTENTS inventories; no weights/model ZIP validation')
    (args.output/'INPUTS.json').write_text(json.dumps(inputs, indent=2)+'\n')
    (args.output/'DOWNLOAD.json').write_text(json.dumps(evidence, indent=2)+'\n')


if __name__ == '__main__':
    main()
