"""Audit the three received Week 6 smoke archives without extracting weights."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src'))
from compartment.data import load_records
from compartment.metrics import evaluate

# Expected sizes/digests supplied by the user, not inferred from filenames.
RUNS = [
    dict(tag='NN_B2_seed43', task='nn', seed=43, backbone='bert-base-uncased',
         complete_bytes=1747725488, complete_sha='43035c72e0ca608a99a65f552b9bc23f9c4079268064773b2b94ceee3ccfc086',
         results_bytes=21603, results_sha='6ecf21e0a9fc540183756e6c35256e457a39f2da8c6450b6021471e1cc1a428d'),
    dict(tag='PV_B2_seed43', task='pv', seed=43, backbone='bert-base-uncased',
         complete_bytes=1747632313, complete_sha='9a608062ae08d65400cd88c4e2646e48f183c73ac2fe2435519e2157336e4d48',
         results_bytes=12530, results_sha='ace7f40c8fd36979a83570a28ea4218acadf1e77abd07d2c43bd0728d7548d18'),
    dict(tag='NN_RoBERTa_B2_seed42', task='nn', seed=42, backbone='FacebookAI/roberta-base',
         complete_bytes=1990777558, complete_sha='5dabe06203b5d81cfa66e0171866e4b128df1044b0987c1a479866bed2c946e1',
         results_bytes=21629, results_sha='be338c7aaee4852baa535cff9543373d419ae3cfd9689edd0ed93c21ca99f899'),
]
RESULT_MEMBERS = {'run_metadata.json', 'metrics.json', 'predictions.tsv', 'target_statistics.tsv',
                  'error_analysis.tsv', 'training_history.csv', 'split_manifest.json', 'error_groups.tsv'}
COMPLETE_MEMBERS = {'README_DOWNLOAD.txt', 'best.pt', 'config.json', 'data_provenance.json',
                    'encoder_config/config.json', 'history.json', 'metrics_summary.csv', 'progress.json',
                    'resume.pt', 'run_metadata.json', 'split_manifest.json',
                    'tokenizer/tokenizer.json', 'tokenizer/tokenizer_config.json', 'CONTENTS.json',
                    'dev/results_bundle.zip'} | {'dev/' + p for p in RESULT_MEMBERS}


def digest_stream(stream):
    h = hashlib.sha256()
    for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
        h.update(chunk)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def compare_metrics(actual, expected):
    if isinstance(expected, dict):
        require(set(actual) == set(expected), 'Metric keys differ')
        for k in expected:
            compare_metrics(actual[k], expected[k])
    elif isinstance(expected, (int, float)):
        require(np.isclose(actual, expected, rtol=1e-10, atol=1e-10), 'Metric value differs')
    else:
        require(actual == expected, 'Metric metadata differs')


def audit(run, downloads, reference, *, smoke=True):
    tag, task = run['tag'], run['task']
    mode = 'smoke' if smoke else 'full'
    paths = {role: downloads / f'{tag}_{mode}_{role}.zip' for role in ('complete', 'results')}
    if not paths['results'].is_file() and task == 'pv':
        paths['results'] = downloads / f'{tag}_{mode}_results (1).zip'
    for role, path in paths.items():
        require(path.stat().st_size == run[role + '_bytes'], role + ' size mismatch')
        with path.open('rb') as f:
            require(digest_stream(f) == run[role + '_sha'], role + ' user SHA mismatch')
    with zipfile.ZipFile(paths['results']) as z:
        require(len(z.namelist()) == len(RESULT_MEMBERS) and set(z.namelist()) == RESULT_MEMBERS, 'Results inventory mismatch')
        require(z.testzip() is None, 'Results CRC failure')
        metadata = json.loads(z.read('run_metadata.json'))
        manifest = json.loads(z.read('split_manifest.json'))
        require((metadata['task'], metadata['model'], metadata['seed']) == (task, 'B2', run['seed']), 'Run identity mismatch')
        cfg = metadata['config']
        require(cfg['backbone'] == run['backbone'] and cfg['smoke'] is smoke, 'Wrong backbone or smoke/full mode')
        require(cfg['epochs'] == (1 if smoke else 8), 'Wrong epoch budget')
        if smoke:
            require(cfg.get('smoke_rows') == 16, 'Wrong smoke row limit')
        else:
            expected_cfg = dict(backbone=run['backbone'],
                                revision={'bert-base-uncased': '86b5e0934494bd15c9632b12f734a8a67f723594',
                                          'FacebookAI/roberta-base': 'e2da8e2f811d1448a5b465c236feacd80ffbac7b'}[run['backbone']],
                                seed=run['seed'], lr=2e-5, batch_size=8, accumulation=2, epochs=8,
                                patience=2, max_length=128, layer=-1, smoke=False, allow_cpu=False,
                                fallback='expression', log_every_batches=20)
            require(cfg == expected_cfg, 'Full config differs from the prepared Week 6 recipe')
        require(set(metadata['actual_split_ids']) == {'train', 'dev'}, 'Run loaded unexpected partitions')
        require(metadata['device'] == 'Tesla T4', 'Unexpected device')
        local_manifest = json.loads((reference / f'data/splits/{task}/split_manifest.json').read_text(encoding='utf-8-sig'))
        require(manifest == local_manifest, 'Reference split mismatch')
        raw = load_records(reference / f'data/train/en-{task}-train.tsv', task)
        by_id = {r['context_id']: r for r in raw}
        for split in ('train', 'dev'):
            expected_ids = [r['context_id'] for r in raw if r['context_id'] in set(manifest['partitions'][split])]
            if smoke:
                expected_ids = expected_ids[:16]
            require(metadata['actual_split_ids'][split] == expected_ids, 'Run ID selection/order mismatch')
        frame = pd.read_csv(io.BytesIO(z.read('predictions.tsv')), sep='\t', dtype={'context_id': str})
        ids = metadata['actual_split_ids']['dev']
        require(len(frame) == len(ids) and frame.context_id.tolist() == ids, 'Prediction ID/order mismatch')
        require(set(frame['task']) == {task} and set(frame['model']) == {'B2'} and set(frame['seed']) == {run['seed']} and set(frame['split']) == {'dev'}, 'Prediction identity mismatch')
        labels = metadata['output_order']
        for j, label in enumerate(labels):
            require(np.isfinite(frame['pred_' + label]).all(), 'Nonfinite predictions')
            require(np.allclose(frame['gold_' + label], [by_id[i]['labels'][j] for i in ids], equal_nan=True), 'Gold/reference mismatch')
        require(frame['context'].tolist() == [by_id[i]['context'] for i in ids], 'Source context mismatch')
        measured, _ = evaluate(frame, task)
        compare_metrics(measured, json.loads(z.read('metrics.json')))
        history = pd.read_csv(io.BytesIO(z.read('training_history.csv')))
        require(len(history) >= 1 and len(history) <= cfg['epochs'], 'Invalid training history length')
        require(metadata['best_epoch'] in history.epoch.tolist(), 'Best epoch missing from training history')
        result_bytes = paths['results'].read_bytes()
        result_members = {name: z.read(name) for name in RESULT_MEMBERS}
    with zipfile.ZipFile(paths['complete']) as z:
        require(len(z.namelist()) == len(COMPLETE_MEMBERS) and set(z.namelist()) == COMPLETE_MEMBERS, 'Complete inventory mismatch')
        contents = json.loads(z.read('CONTENTS.json'))
        require((contents['task'], contents['model'], contents['seed'], contents['smoke']) == (task, 'B2', run['seed'], smoke), 'CONTENTS identity mismatch')
        items = contents['files']
        require(len(items) == len(COMPLETE_MEMBERS) - 1 and {i['name'] for i in items} == COMPLETE_MEMBERS - {'CONTENTS.json'}, 'CONTENTS inventory mismatch')
        for item in items:
            require(z.getinfo(item['name']).file_size == item['bytes'], 'Member size mismatch')
        # Reading each member to EOF validates its ZIP CRC, including best/resume.
        for name in z.namelist():
            with z.open(name) as member:
                digest_stream(member)
        require(z.read('dev/results_bundle.zip') == result_bytes, 'Embedded results differ')
        for name, data in result_members.items():
            require(z.read('dev/' + name) == data, 'Complete dev member mismatch')
        require(json.loads(z.read('config.json')) == cfg, 'Complete config mismatch')
        require(json.loads(z.read('split_manifest.json')) == manifest, 'Complete manifest mismatch')
        top = json.loads(z.read('run_metadata.json'))
        require((top['task'], top['model'], top['seed'], top['config']) == (task, 'B2', run['seed'], cfg), 'Complete metadata mismatch')
    return dict(tag=tag, task=task, model='B2', seed=run['seed'], backbone=run['backbone'],
                status=('SMOKE' if smoke else 'FULL') + '_ARCHIVES_VERIFIED', smoke=smoke,
                train_rows=len(metadata['actual_split_ids']['train']), dev_rows=len(ids),
                full_partition_rows={k: len(v) for k, v in manifest['partitions'].items()},
                user_sizes_hashes_match=True, complete_crc_inventory_ok=True,
                embedded_results_match=True, reference_ids_gold_context_match=True,
                metrics_recomputed_match=True, test_loaded=False, checkpoint_inference_tested=False,
                saved_version_url=None, device=metadata['device'], packages=metadata['packages'],
                elapsed_seconds=metadata['elapsed_seconds_this_invocation'],
                preprocessing=metadata['preprocessing'], **({'smoke_metrics': measured} if smoke else {'full_metrics': measured}),
                best_epoch_index=metadata['best_epoch'], epochs_executed=len(history),
                files={role: dict(name=path.name, bytes=path.stat().st_size, sha256=run[role + '_sha']) for role, path in paths.items()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--downloads', type=Path, required=True)
    parser.add_argument('--reference-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path(__file__).with_name('SMOKE_VERIFICATION.json'))
    args = parser.parse_args()
    results = []
    for run in RUNS:
        print('Checking:', run['tag'], flush=True)
        results.append(audit(run, args.downloads, args.reference_root))
        print('PASS smoke archive:', run['tag'], flush=True)
    evidence = dict(verified_on='2026-12-13', scope='three smoke runs only; not Week 6 full completion',
                    full_runs_received=0, user_selected_dataset='minhdat27/cosense-data',
                    differs_from_team_week6_plan=True, runs=results)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(evidence, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print('ALL THREE SMOKE ARCHIVES VERIFIED; no full-run or checkpoint-inference claim', flush=True)


if __name__ == '__main__':
    main()
