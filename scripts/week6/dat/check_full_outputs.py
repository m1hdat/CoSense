"""Verify the new full archives and count distinct task/backbone/seed coverage."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

from check_smoke_outputs import audit, digest_stream, require

RUNS = [
    dict(tag='NN_B2_seed43', task='nn', seed=43, backbone='bert-base-uncased',
         complete_bytes=1748005276, complete_sha='c75d12a0a72042afdb2bcb56caa15b0d6f67fe7d5ea0afe2a66c5f8e56ae4872',
         results_bytes=157580, results_sha='b697071fcc426be1750523f32f91b1deca323a5b37f3caeb9fce2f3409984e45'),
    dict(tag='PV_B2_seed43', task='pv', seed=43, backbone='bert-base-uncased',
         complete_bytes=1747731979, complete_sha='1652106e05ab207df1bc28128fbdb4d5ba1eedc47e3a127fd1a1db910b084f78',
         results_bytes=60589, results_sha='c3cddcff93c91166d4889ddaec91afc6c6d7186bc615a521bef13529c30236d9'),
    dict(tag='NN_RoBERTa_B2_seed42', task='nn', seed=42, backbone='FacebookAI/roberta-base',
         complete_bytes=1991058909, complete_sha='c7b531303865b5bbdaacd01bc468d7a66958bd85300939b8b7828a5312909c16',
         results_bytes=158115, results_sha='f2f90eec7802884d12a2191b46d6b71b167a424d20f3586f6f0608a7e326d98d'),
]


def summarize_coverage(new_runs, reusable_runs):
    keys = {(r['task'], r.get('backbone', 'bert-base-uncased'), r['seed']) for r in new_runs + reusable_runs}
    expected = {('nn', 'bert-base-uncased', s) for s in (43, 44)} | {('pv', 'bert-base-uncased', s) for s in (43, 44)} | {('nn', 'FacebookAI/roberta-base', s) for s in (42, 43, 44)}
    return dict(distinct_required_full_runs_verified=len(keys & expected), required_full_runs=7,
                remaining=[dict(task=t, backbone=b, seed=s) for t, b, s in sorted(expected - keys)],
                rerun_task_seed_not_counted_as_new_seed=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--downloads', type=Path, required=True)
    parser.add_argument('--reference-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path(__file__).with_name('FULL_VERIFICATION.json'))
    args = parser.parse_args()
    results = []
    for run in RUNS:
        print('Checking FULL:', run['tag'], flush=True)
        result = audit(run, args.downloads, args.reference_root, smoke=False)
        if run['backbone'] == 'bert-base-uncased':
            with zipfile.ZipFile(args.downloads / f"{run['tag']}_full_results.zip") as archive:
                current = pd.read_csv(io.BytesIO(archive.read('predictions.tsv')), sep='\t', dtype={'context_id': str})
            previous = pd.read_csv(args.reference_root / f"results/{run['task']}/B2_seed{run['seed']}/dev/predictions.tsv",
                                   sep='\t', dtype={'context_id': str})
            require(current.context_id.tolist() == previous.context_id.tolist(), 'Prior full dev IDs differ')
            columns = [c for c in current if c.startswith('pred_')]
            difference = float(np.max(np.abs(current[columns].to_numpy() - previous[columns].to_numpy())))
            result['prior_same_seed_prediction_comparison'] = dict(ids_order_match=True, max_absolute_difference=difference,
                                                                   predictions_identical=difference == 0.0)
        result['duplicate_results_files'] = []
        # Browser duplicate download is evidence of the same run, not another seed/run.
        duplicate = args.downloads / f"{run['tag']}_full_results (1).zip"
        if duplicate.is_file():
            with duplicate.open('rb') as stream:
                require(digest_stream(stream) == run['results_sha'], 'Duplicate download differs from user manifest')
            result['duplicate_results_files'].append(dict(name=duplicate.name, same_bytes_hash=True))
        results.append(result)
        print('PASS full archive:', run['tag'], 'dev rows', result['dev_rows'], flush=True)
    old_path = Path(__file__).with_name('EXISTING_FULL_VERIFICATION.json')
    existing = json.loads(old_path.read_text(encoding='utf-8'))
    coverage = summarize_coverage(results, existing['runs'])
    evidence = dict(verified_on='2026-12-14', status='PARTIAL_FIVE_OF_SEVEN_ON_USER_SELECTED_SPLIT',
                    user_selected_dataset='minhdat27/cosense-data', dev_rows=dict(nn=504, pv=231),
                    team_plan_505_236_satisfied=False, saved_version_urls_missing=True,
                    new_full_archives_verified=3, coverage=coverage,
                    reusable_evidence_file=old_path.name,
                    reusable_evidence_sha256=hashlib.sha256(old_path.read_bytes()).hexdigest(),
                    checkpoint_inference_executed=False, test_loaded=False, runs=results)
    args.output.write_text(json.dumps(evidence, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print('FULL AUDIT COMPLETE:', json.dumps(coverage), flush=True)


if __name__ == '__main__':
    main()
