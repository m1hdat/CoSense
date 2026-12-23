"""Notebook runner: feature-only inference, optional dev reference replay."""
import csv
import hashlib
import io
import json
import tempfile
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd


def read_dev_reference(path):
    path = Path(path)
    required = ('split_manifest.json','run_metadata.json','predictions.tsv')
    if path.is_dir():
        if any(not (path/name).is_file() for name in required):
            raise ValueError('Reference folder must contain split_manifest.json, run_metadata.json and predictions.tsv.')
        payload = {name:(path/name).read_bytes() for name in required}
    else:
        with zipfile.ZipFile(path) as archive:
            if archive.testzip() is not None:
                raise ValueError('Reference results CRC failed.')
            payload = {name:archive.read(name) for name in required}
    return (json.loads(payload['split_manifest.json']),json.loads(payload['run_metadata.json']),
            pd.read_csv(io.BytesIO(payload['predictions.tsv']),sep='\t',dtype={'context_id':str}))


def compare_dev_replay(frame, reference, labels):
    if frame['context_id'].astype(str).tolist() != reference['context_id'].astype(str).tolist():
        raise ValueError('Replay and reference ID/order differ.')
    columns = ['pred_' + label for label in labels]
    actual, expected = frame[columns].to_numpy(float), reference[columns].to_numpy(float)
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError('Non-finite replay or reference prediction.')
    if not np.array_equal(actual.round(4), expected.round(4)):
        raise ValueError('Dev replay differs at four decimal places; investigate before final use.')
    def fallback(f):
        return f['fallback_reason'].fillna('').astype(str).str.len().gt(0).to_numpy()
    if not np.array_equal(fallback(frame), fallback(reference)):
        raise ValueError('Replay fallback flags differ from the training reference.')
    return dict(rows=len(frame), matches_four_decimals=True,
                max_absolute_difference=float(np.max(np.abs(actual - expected))),
                fallback_rows=int(fallback(frame).sum()), fallback_matches=True)


def run_week7_prediction():
    reference = None
    temporary_input = None
    if MODE == 'replay_dev':
        folder = locate_frozen_task(DATA_ROOT, TASK, Path(tempfile.gettempdir())/'week7_replay_input')
        info = json.loads((folder/'dataset_info.json').read_text(encoding='utf-8-sig'))
        manifest = json.loads((folder/f'split_manifest_{TASK}.json').read_text(encoding='utf-8-sig'))
        raw_path = folder/f'en-{TASK}-train.tsv'
        if hashlib.sha256(raw_path.read_bytes()).hexdigest() != info['files_sha256'][raw_path.name]:
            raise ValueError('Input TSV hash differs from dataset_info.json.')
        ref_manifest,ref_meta,reference = read_dev_reference(RESULTS_PATH)
        if ref_manifest != manifest:
            raise ValueError('Reference results and Input Dataset have different frozen splits.')
        if (ref_meta['task'], ref_meta['model'], ref_meta['seed']) != (TASK, MODEL, SEED):
            raise ValueError('Reference results do not match TASK/MODEL/SEED.')
        smoke_reference = ref_meta['config']['smoke']
        if smoke_reference and not ALLOW_SMOKE_CHECKPOINT:
            raise ValueError('Smoke reference is not a final full dev replay.')
        # Select only feature columns; no gold or annotation Std is written to inference input.
        fields = ['ContextID', SCHEMAS[TASK]['target'], *SCHEMAS[TASK]['parts'], 'Context']
        with raw_path.open(encoding='utf-8-sig', newline='') as stream:
            features = [{key: row[key] for key in fields} for row in csv.DictReader(stream, delimiter='\t')
                        if row['ContextID'] in set(manifest['partitions']['dev'])]
        if smoke_reference:
            features = features[:ref_meta['config']['smoke_rows']]
        if reference['context_id'].tolist() != [r['ContextID'] for r in features]:
            raise ValueError('Reference is not the complete expected dev set (or explicit smoke subset).')
        temporary_input = tempfile.TemporaryDirectory(prefix='week7-dev-features-')
        input_tsv = Path(temporary_input.name)/f'{TASK}_dev_unlabeled.tsv'
        with input_tsv.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, delimiter='\t', lineterminator='\n')
            writer.writeheader()
            writer.writerows(features)
    else:
        input_tsv = INPUT_PATH
    try:
        frame, prediction_manifest = run_unlabeled_prediction(
            MODEL_PATH, MODEL_PREFIX, input_tsv, TASK, OUTPUT_DIR,
            expected_model=MODEL, expected_seed=SEED, expected_backbone=EXPECTED_BACKBONE,
            allow_smoke=ALLOW_SMOKE_CHECKPOINT,
            expected_config=ref_meta['config'] if reference is not None else None)
        if reference is not None:
            proof = compare_dev_replay(frame, reference, SCHEMAS[TASK]['labels'])
            proof.update(mode='dev_replay', smoke=ref_meta['config']['smoke'], test_metrics_computed=False)
            (OUTPUT_DIR/'DEV_REPLAY_VERIFICATION.json').write_text(json.dumps(proof, indent=2)+'\n', encoding='utf-8')
            print('DEV_REPLAY_PASS:', json.dumps(proof))
        print('PREDICT_READY: no test scoring, no training, no automatic upload')
    finally:
        if temporary_input is not None:
            temporary_input.cleanup()


run_week7_prediction()
