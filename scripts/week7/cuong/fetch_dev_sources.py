"""Fetch B1/B2 development sources for provisional week7 tables; no weights."""
import argparse
import copy
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/'scripts/week6/cuong'))
from fetch_dat_results import fetch_run


def fetch_slot(task, model, seed, policy, output, caches):
    family = policy['chosen_backbones'][task]
    source = policy['datasets'][task][model]
    tag = f'{task.upper()}_{family}_{model}_seed{seed}_full'
    relative = Path(source['ref'].replace('/', '__'))/'v1'/tag/'CONTENTS.json'
    reuse = next((p for p in caches if (p/relative).is_file()), None)
    run_policy = copy.deepcopy(policy)
    run_policy['source_datasets'] = {task: source}
    run = fetch_run((task, family, seed), output, reuse, run_policy, model=model)
    return dict(run, model=model)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, default=Path(__file__).with_name('protocol.json'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reuse-members', type=Path, nargs='*', default=[])
    args = parser.parse_args()
    policy = json.loads(args.protocol.read_text())
    if policy['evaluation_split'] != 'dev' or policy['internal_test'] != 'closed':
        parser.error('This retriever supports development analysis only')
    if (args.output/'DOWNLOAD.json').exists():
        parser.error('Completed download already exists; use a new output directory')
    jobs = [(task, model, seed) for task in policy['chosen_backbones']
            for model in policy['models'] for seed in policy['training_seeds']]
    runs = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(fetch_slot, *job, policy, args.output, args.reuse_members) for job in jobs]
        for future in as_completed(futures):
            run = future.result(); runs.append(run)
            print('Verified dev source:', run['tag'], flush=True)
    runs.sort(key=lambda r: (r['task'], r['model'], r['seed']))
    inputs = dict(reference_bundles={r['task']: r['bundle'] for r in runs if r['model']=='B2' and r['seed']==42},
        runs=[dict(task=r['task'], model=r['model'], family=r['family'], seed=r['seed'], path=r['bundle'],
                   source_url=r['source_url'], saved_version_url=None) for r in runs])
    evidence = dict(version='week7-cuong-dev-sources-v1', retrieved_on=datetime.now(timezone.utc).isoformat(),
        protocol=policy['version'], runs=runs, scope='version1 dev members checked against CONTENTS inventories',
        gpu_training_executed=False, internal_test_used=False, final_run_evidence=False)
    (args.output/'INPUTS.json').write_text(json.dumps(inputs, indent=2)+'\n')
    (args.output/'DOWNLOAD.json').write_text(json.dumps(evidence, indent=2)+'\n')


if __name__ == '__main__':
    main()
