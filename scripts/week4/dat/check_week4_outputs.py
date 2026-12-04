"""Audit received Kaggle outputs without executing code from the archive.

Use --reference-root for the historical 504/231 frozen split; current main's
505/236 bundle is a different experiment and must not be mixed with these runs.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import shutil
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
import pandas as pd
from compartment.data import SCHEMAS, load_records
from compartment.metrics import evaluate
from compartment.splits import validate_splits
from compartment.artifacts import validate_submission


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def copy_member(archive, name, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise ValueError(f'Preserve existing output: {destination.name}')
    with archive.open(name) as src, destination.open('wb') as dst:
        shutil.copyfileobj(src, dst, 4 * 1024 * 1024)


def close_number(actual, expected):
    if actual is None or expected is None:
        assert actual is expected, (actual, expected)
    else:
        assert np.isclose(actual, expected, atol=1e-12, rtol=0), (actual, expected)


def notebook_status(archive, group):
    # Read source only as text. Never exec downloaded notebook cells.
    nb = json.loads(archive.read(group + '/__notebook__.ipynb'))
    errors, streams = [], []
    for c in nb['cells']:
        for o in c.get('outputs', []):
            if o.get('output_type') == 'error':
                errors.append(o.get('ename'))
            text = o.get('text', '')
            streams.append(''.join(text) if isinstance(text, list) else text)
    pm = nb['metadata']['papermill']
    assert not errors and pm['exception'] is None
    text = '\n'.join(streams)
    marker = 'BOTH_ENV_MATCHED_RUNS_READY' if group == '01_envmatch' else 'PREDICTIONS_READY'
    assert marker in text
    if group == '01_envmatch':
        assert 'ENVIRONMENT_MATCHED:' in text
    return dict(no_error_outputs=True, success_marker=marker, start_time_utc=pm['start_time'],
                end_time_utc=pm['end_time'], notebook_seconds=pm['duration'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--archive', required=True)
    ap.add_argument('--reference-root', required=True)
    ap.add_argument('--output', required=True)
    args = ap.parse_args()
    ref, output = Path(args.reference_root), Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise ValueError('Choose an empty --output; audit never overwrites results')
    output.mkdir(parents=True, exist_ok=True)
    source = Path(args.archive)
    audit = dict(archive_name=source.name, archive_bytes=source.stat().st_size,
                 reference_protocol='historical frozen split: NN504/PV231 dev; distinct from current main NN505/PV236',
                 not_test_evaluation=True, saved_version_urls_verified=False, envmatch=[], predict=[])
    metrics_rows = []
    with zipfile.ZipFile(source) as archive:
        names = archive.namelist()
        assert len(names) == len(set(names))
        assert {x.split('/')[0] for x in names} == {'01_envmatch', '02_predict_nn', '03_predict_pv'}
        for name in names:
            p = PurePosixPath(name)
            if p.is_absolute() or '..' in p.parts or '\\' in name or ':' in name:
                raise ValueError('Unsafe archive member')
        print('Checking full outer ZIP CRC...', flush=True)
        assert archive.testzip() is None
        audit['outer_crc_ok'] = True
        audit['archive_sha256'] = digest(source)
        audit['notebooks'] = {g: notebook_status(archive, g) for g in ['01_envmatch', '02_predict_nn', '03_predict_pv']}
        # Keep notebook outputs local as evidence; they may contain source contexts.
        for group in audit['notebooks']:
            for name in ['__notebook__.ipynb', '__output__.json']:
                copy_member(archive, group + '/' + name, output / 'execution' / group / name)
        for model in ('B1', 'B2'):
            tag = f'NN_{model}_seed42_full'
            root = output / 'envmatch' / f'{model}_seed42_envmatch'
            pub = json.loads(archive.read(f'01_envmatch/{tag}_ARTIFACTS.json'))
            assert (pub['task'], pub['model'], pub['seed'], pub['smoke'], pub['status']) == ('nn', model, 42, False, 'OUTPUTS_READY')
            copy_member(archive, f'01_envmatch/{tag}_ARTIFACTS.json', root / 'ARTIFACTS.json')
            for item in pub['files']:
                assert item['role'] in ['complete', 'results'] and PurePosixPath(item['name']).name == item['name']
                target = root / (item['role'] + '.zip')
                copy_member(archive, '01_envmatch/' + item['name'], target)
                assert target.stat().st_size == item['bytes'] and digest(target) == item['sha256']
            original = f'01_envmatch/cosense_outputs/{tag}/'
            meta = json.loads(archive.read(original + 'run_metadata.json'))
            for seed in [43, 44]:
                baseline = read(ref / f'results/nn/{model}_seed{seed}/run_metadata.json')
                assert (meta['packages'], meta['python'], meta['device']) == (baseline['packages'], baseline['python'], baseline['device'])
                assert {k: v for k, v in meta['config'].items() if k != 'seed'} == {k: v for k, v in baseline['config'].items() if k != 'seed'}
            assert meta['config']['seed'] == 42 and not meta['config']['smoke']
            assert set(meta['actual_split_ids']) == {'train', 'dev'}, 'Internal test must remain closed'
            manifest = json.loads(archive.read(original + 'split_manifest.json'))
            assert manifest == read(ref / 'data/splits/nn/split_manifest.json')
            records = load_records(ref / 'data/train/en-nn-train.tsv', 'nn')
            assert validate_splits(records, manifest)
            raw = {r['context_id']: r for r in records}
            with zipfile.ZipFile(root / 'results.zip') as result:
                assert result.testzip() is None
                for name in result.namelist():
                    assert PurePosixPath(name).name == name
                    (root / 'dev').mkdir(exist_ok=True)
                    (root / 'dev' / name).write_bytes(result.read(name))
                frame = pd.read_csv(io.BytesIO(result.read('predictions.tsv')), sep='\t', dtype={'context_id': str})
                assert result.read('predictions.tsv') == archive.read(original + 'dev/predictions.tsv')
                saved = json.loads(result.read('metrics.json'))
            ids = frame.context_id.tolist()
            assert len(ids) == 504 and not frame.context_id.duplicated().any()
            assert ids == manifest['partitions']['dev']
            for split in ['train', 'dev']:
                assert meta['actual_split_ids'][split] == manifest['partitions'][split]
            assert frame['model'].eq(model).all() and frame['seed'].eq(42).all() and frame['split'].eq('dev').all()
            for row in frame.to_dict('records'):
                record = raw[row['context_id']]
                for k in ['target', 'context', 'part1', 'part2', 'alignment_status']:
                    assert row[k] == record[k]
                for i, label in enumerate(SCHEMAS['nn']['labels']):
                    close_number(row['gold_' + label], record['labels'][i])
            assert np.isfinite(frame[['pred_ModAvg', 'pred_HeadAvg']].to_numpy()).all()
            computed, _ = evaluate(frame, 'nn')
            pilot = read(ref / f'results/nn/{model}_seed42/dev/metrics.json')
            for label in SCHEMAS['nn']['labels']:
                c, s, old = computed['outputs'][label], saved['outputs'][label], pilot['outputs'][label]
                close_number(c['spearman']['value'], s['spearman']['value'])
                close_number(c['rmse'], s['rmse'])
                close_number(c['delta_mae_macro'], s['delta_mae_macro'])
                metrics_rows.append(dict(model=model, seed=42, output=label,
                    pilot_spearman=old['spearman']['value'], envmatch_spearman=c['spearman']['value'],
                    spearman_delta=c['spearman']['value']-old['spearman']['value'],
                    pilot_rmse=old['rmse'], envmatch_rmse=c['rmse'], rmse_delta=c['rmse']-old['rmse']))
            with zipfile.ZipFile(root / 'complete.zip') as complete:
                assert complete.testzip() is None
                assert complete.read('dev/predictions.tsv') == (root / 'dev/predictions.tsv').read_bytes()
                assert json.loads(complete.read('run_metadata.json')) == meta
                for name in ['best.pt', 'resume.pt', 'tokenizer/tokenizer.json', 'encoder_config/config.json']:
                    assert complete.getinfo(name).file_size > 0
            (root / 'run_metadata.json').write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')
            audit['envmatch'].append(dict(model=model, task='nn', seed=42, rows=504,
                matched_environment_all_four_reference_runs=True, config_matches_except_seed=True,
                frozen_split_match=True, metrics_recomputed_match=True, complete_and_results_crc_ok=True,
                publication_hashes_match=True, internal_test_closed=True, weights_and_resume_present=True,
                training_seconds=meta['elapsed_seconds_this_invocation'], best_epoch_one_based=meta['best_epoch']+1,
                device=meta['device'], packages=meta['packages'], python=meta['python']))
            print('PASS envmatch', model, flush=True)
        for task, group in [('nn', '02_predict_nn'), ('pv', '03_predict_pv')]:
            prefix = f'{group}/predict_{task}_b2_seed43/'
            root = output / 'predict' / task
            manifest = json.loads(archive.read(prefix + 'PREDICT_MANIFEST.json'))
            assert (manifest['task'], manifest['model'], manifest['seed']) == (task, 'B2', 43)
            baseline = read(ref / f'results/{task}/B2_seed43/run_metadata.json')
            assert (manifest['packages'], manifest['python'], manifest['device']) == (baseline['packages'], baseline['python'], baseline['device'])
            copy_member(archive, prefix + 'PREDICT_MANIFEST.json', root / 'PREDICT_MANIFEST.json')
            for name, info in manifest['files'].items():
                assert PurePosixPath(name).name == name
                copy_member(archive, prefix + name, root / name)
                assert (root / name).stat().st_size == info['bytes'] and digest(root / name) == info['sha256']
            frame = pd.read_csv(root / 'predictions.tsv', sep='\t', dtype={'context_id': str})
            expected = pd.read_csv(ref / f'results/{task}/B2_seed43/dev/predictions.tsv', sep='\t', dtype={'context_id': str})
            columns = ['pred_' + label for label in SCHEMAS[task]['labels']]
            assert list(frame.columns) == ['context_id', *columns]
            assert frame.context_id.tolist() == expected.context_id.tolist()
            assert len(frame) == manifest['rows'] and len(frame) == (504 if task == 'nn' else 231)
            actual, previous = frame[columns].to_numpy(float), expected[columns].to_numpy(float)
            assert np.isfinite(actual).all()
            delta = float(np.max(np.abs(actual-previous)))
            rounded = int(np.count_nonzero(np.round(actual, 4) != np.round(previous, 4)))
            assert delta <= 1e-4
            assert validate_submission(root / f'en-{task}-pred.tsv', frame.context_id.tolist(), task)
            values = pd.read_csv(root / f'en-{task}-pred.tsv', sep='\t', header=None, dtype={0: str})
            assert np.allclose(values.iloc[:, 1:].to_numpy(float), actual, atol=5e-9, rtol=0)
            unlabeled = ref / f'results/week4_dat/kaggle_inputs/{task}_dev_unlabeled.tsv'
            assert digest(unlabeled) == manifest['input_sha256']
            with unlabeled.open(encoding='utf-8-sig', newline='') as stream:
                fields = csv.DictReader(stream, delimiter='\t').fieldnames
            assert not set(SCHEMAS[task]['labels'] + SCHEMAS[task]['std']) & set(fields)
            assert manifest['fallback_rows'] == baseline['preprocessing']['dev']['fallback']
            audit['predict'].append(dict(task=task, model='B2', seed=43, rows=len(frame), device=manifest['device'],
                seconds=manifest['elapsed_seconds'], max_absolute_difference=delta, rounded_4dp_differing_values=rounded,
                rounded_4dp_exact=rounded == 0, tolerance_1e4_pass=True, no_gold_input=True,
                input_sha_matches=True, output_hashes_match=True, ids_match=True, submission_valid=True,
                fallback_matches=True, fallback_rows=manifest['fallback_rows'], same_environment_as_reference=True))
            print('PASS PREDICT', task, 'max diff', delta, 'round4 differences', rounded, flush=True)
    audit['envmatch_vs_pilot'] = metrics_rows
    output.joinpath('verification.json').write_text(json.dumps(audit, indent=2) + '\n', encoding='utf-8')
    pd.DataFrame(metrics_rows).to_csv(output / 'envmatch_vs_pilot.csv', index=False)
    print('AUDIT COMPLETE', json.dumps(dict(envmatch=len(audit['envmatch']), predict=audit['predict'], comparisons=metrics_rows)), flush=True)


if __name__ == '__main__':
    main()
