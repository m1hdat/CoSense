"""Validate week-5 output ZIPs, IDs and format; never load gold or score test."""
import argparse
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
from pathlib import Path
import shutil
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
import pandas as pd
from compartment.artifacts import validate_submission, submission_zip
from compartment.data import SCHEMAS


def digest(data):
    return hashlib.sha256(data).hexdigest()


def check_archive(path, task, input_path, expected_ids, expected_environment, output):
    path, input_path, output = Path(path), Path(input_path), Path(output)
    labels = SCHEMAS[task]['labels']
    input_bytes = input_path.read_bytes()
    reader = csv.DictReader(io.StringIO(input_bytes.decode('utf-8-sig')), delimiter='\t')
    assert not set(labels + SCHEMAS[task]['std']) & set(reader.fieldnames)
    input_ids = [row['ContextID'] for row in reader]
    assert input_ids == expected_ids and len(set(input_ids)) == len(input_ids)
    with zipfile.ZipFile(path) as archive:
        members = archive.namelist()
        expected = {f'en-{task}-pred.tsv', 'predictions.tsv', 'PREDICT_MANIFEST.json'}
        if len(members) != 3 or set(members) != expected:
            raise ValueError('Unexpected ZIP members; expected only predictions and manifest at root')
        assert archive.testzip() is None
        metadata = json.loads(archive.read('PREDICT_MANIFEST.json'))
        assert (metadata['task'], metadata['model'], metadata['seed']) == (task, 'B2', 43)
        assert metadata['purpose'] == 'week5_unlabeled_test_rehearsal'
        assert metadata['test_metrics_computed'] is False
        assert metadata['input_sha256'] == digest(input_bytes)
        assert metadata['rows'] == len(expected_ids) and metadata['missing_ids'] == 0
        assert metadata['output_order'] == labels
        for k in ['device', 'python', 'packages']:
            assert metadata[k] == expected_environment[k], f'Environment mismatch: {k}'
        assert metadata['device'] == 'Tesla T4'
        assert metadata['elapsed_seconds'] > 0
        assert set(metadata['files']) == {f'en-{task}-pred.tsv', 'predictions.tsv'}
        for name, info in metadata['files'].items():
            data = archive.read(name)
            assert len(data) == info['bytes'] and digest(data) == info['sha256'], 'Output hash/size mismatch'
        frame = pd.read_csv(io.BytesIO(archive.read('predictions.tsv')), sep='\t', dtype={'context_id': str})
        columns = ['pred_' + label for label in labels]
        assert list(frame.columns) == ['context_id', *columns]
        assert frame.context_id.tolist() == expected_ids
        predictions = frame[columns].to_numpy(float)
        assert np.isfinite(predictions).all()
        # Compare serialization formats only; no gold labels or metric functions.
        submission_bytes = archive.read(f'en-{task}-pred.tsv')
        rows = list(csv.reader(io.StringIO(submission_bytes.decode('utf-8')), delimiter='\t'))
        assert [r[0] for r in rows] == expected_ids
        assert all(len(r) == len(labels) + 1 for r in rows)
        values = np.array([[float(v) for v in r[1:]] for r in rows])
        assert np.isfinite(values).all() and np.allclose(values, predictions, atol=5e-9, rtol=5e-9)
        if output.exists() and any(output.iterdir()):
            raise ValueError('Preserve existing output; choose a new folder')
        output.mkdir(parents=True, exist_ok=True)
        for name in members:
            (output / name).write_bytes(archive.read(name))
        assert validate_submission(output / f'en-{task}-pred.tsv', expected_ids, task)
    return dict(task=task, model='B2', seed=43, rows=len(expected_ids), device=metadata['device'],
                seconds=metadata['elapsed_seconds'], packages=metadata['packages'], python=metadata['python'],
                ids_missing=0, ids_order_matches=True, submission_valid=True, zip_crc_ok=True,
                output_hashes_match=True, input_hash_matches=True, no_gold_input=True,
                test_metrics_computed=False, environment_matches_seed43=True,
                fallback_rows=metadata['fallback_rows'], source_zip_name=path.name,
                source_zip_bytes=path.stat().st_size, source_zip_sha256=digest(path.read_bytes()),
                saved_version_url=None)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--nn-zip', required=True)
    parser.add_argument('--pv-zip', required=True)
    parser.add_argument('--reference-root', required=True)
    parser.add_argument('--inputs', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    ref, inputs, out = Path(args.reference_root), Path(args.inputs), Path(args.output)
    if out.exists() and any(out.iterdir()):
        raise ValueError('Use an empty --output directory')
    out.mkdir(parents=True, exist_ok=True)
    checks = []
    for task, path, count in [('nn', args.nn_zip, 507), ('pv', args.pv_zip, 236)]:
        ids = list(map(str, json.loads((ref/f'data/splits/{task}/split_manifest.json').read_text(encoding='utf-8-sig'))['partitions']['test']))
        assert len(ids) == count
        environment = json.loads((ref/f'results/{task}/B2_seed43/run_metadata.json').read_text(encoding='utf-8'))
        result = check_archive(path, task, inputs/f'{task}_test_unlabeled.tsv', ids, environment, out/task)
        shutil.copyfile(path, out/f'week5_predict_{task}_test_b2_seed43.zip')
        checks.append(result)
        print('PASS received output:', json.dumps(result), flush=True)
    submission_zip(out/'week5_submission_rehearsal.zip', [out/f'{task}/en-{task}-pred.tsv' for task in ['nn','pv']])
    with zipfile.ZipFile(out/'week5_submission_rehearsal.zip') as archive:
        assert archive.testzip() is None
    evidence = dict(purpose='week5_unlabeled_test_submission_rehearsal',
                    validated_on=datetime.now(timezone(timedelta(hours=7))).date().isoformat(), test_metrics_computed=False,
                    official_submission_attempted=False, runs=checks,
                    combined_zip='week5_submission_rehearsal.zip')
    (out/'KAGGLE_VERIFICATION.json').write_text(json.dumps(evidence, indent=2) + '\n', encoding='utf-8')
    print('BOTH KAGGLE TEST OUTPUTS VERIFIED; no scoring, no official submission', flush=True)


if __name__ == '__main__':
    main()
