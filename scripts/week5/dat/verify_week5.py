"""Run the delivered notebooks on test features, with scoring disabled."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import zipfile

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
ROOT = Path(__file__).resolve().parents[3]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--reference-root', required=True)
    parser.add_argument('--inputs', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    ref, inputs, out = Path(args.reference_root).resolve(), Path(args.inputs).resolve(), Path(args.output).resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError('Use an empty output directory')
    out.mkdir(parents=True, exist_ok=True)
    import numpy as np
    import torch
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    checks = []
    def no_scoring(*args, **kwargs):
        raise AssertionError('Test scoring is forbidden in this rehearsal')
    for task, number, count in [('nn', '01', 507), ('pv', '02', 236)]:
        path = ROOT / f'scripts/week5/dat/{number}_PREDICT_{task.upper()}_TEST_B2_seed43.ipynb'
        notebook = json.loads(path.read_text(encoding='utf-8'))
        model = ref / f'results/week4_dat/kaggle_inputs/{task.upper()}_B2_seed43_model.zip'
        input_tsv = inputs / f'{task}_test_unlabeled.tsv'
        config = ''.join(notebook['cells'][1]['source'])
        config = config.replace('MODEL_PATH = r""', 'MODEL_PATH = ' + repr(model.as_posix()), 1)
        config = config.replace('INPUT_PATH = r""', 'INPUT_PATH = ' + repr(input_tsv.as_posix()), 1)
        config = config.replace(f"Path('/kaggle/working/week5_predict_{task}_test_b2_seed43')", f'Path({(out/task).as_posix()!r})', 1)
        ns = {}
        exec(compile(config, 'week5:config', 'exec'), ns)
        for index in [3, 4, 5, 6]:
            exec(compile(''.join(notebook['cells'][index]['source']), f'week5:cell{index}', 'exec'), ns)
        ns['evaluate'] = no_scoring
        ns['compare_predictions'] = no_scoring
        ns['error_groups'] = no_scoring
        print('START TEST INFERENCE (no scoring):', task, count, flush=True)
        exec(compile(''.join(notebook['cells'][7]['source']), 'week5:run', 'exec'), ns)
        frame, manifest = ns['frame'], ns['prediction_manifest']
        expected_ids = list(map(str, json.loads((ref/f'data/splits/{task}/split_manifest.json').read_text(encoding='utf-8-sig'))['partitions']['test']))
        assert len(frame) == count and frame.context_id.astype(str).tolist() == expected_ids
        assert frame.filter(regex='^(gold_|annotation_std_)').isna().all().all()
        assert np.isfinite(frame.filter(regex='^pred_').to_numpy(float)).all()
        assert ns['validate_submission'](out/task/f'en-{task}-pred.tsv', expected_ids, task)
        with zipfile.ZipFile(out / f'{task}.zip') as archive:
            assert archive.testzip() is None
            assert set(archive.namelist()) == {f'en-{task}-pred.tsv', 'predictions.tsv', 'PREDICT_MANIFEST.json'}
        checks.append(dict(task=task, model='B2', seed=43, rows=count, ids_missing=0,
                           ids_order_matches_frozen_test=True, submission_valid=True,
                           test_metrics_computed=False, scoring_functions_disabled=True,
                           no_gold_input=True, seconds=manifest['elapsed_seconds'], device=manifest['device'],
                           fallback_rows=manifest['fallback_rows'], notebook_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        (out/'VERIFICATION.json').write_text(json.dumps(checks, indent=2) + '\n', encoding='utf-8')
        print('PASS test rehearsal:', json.dumps(checks[-1]), flush=True)
    with zipfile.ZipFile(out/'week5_submission_rehearsal.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        for task in ['nn', 'pv']:
            archive.write(out/task/f'en-{task}-pred.tsv',f'en-{task}-pred.tsv')
    print('ALL TEST REHEARSALS READY (no metrics, no official submission)', flush=True)


if __name__ == '__main__':
    main()
