"""Check whether earlier BERT full runs can be reused on the user's current split."""
import argparse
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
from check_smoke_outputs import compare_metrics, digest_stream, require


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--reference-root', type=Path, required=True)
    args = parser.parse_args()
    ref = args.reference_root.resolve()
    runs = []
    for task in ('nn', 'pv'):
        manifest = json.loads((ref / f'data/splits/{task}/split_manifest.json').read_text(encoding='utf-8-sig'))
        records = load_records(ref / f'data/train/en-{task}-train.tsv', task)
        expected_ids = [r['context_id'] for r in records if r['context_id'] in set(manifest['partitions']['dev'])]
        byid = {r['context_id']: r for r in records}
        maps = []
        for seed in (43, 44):
            base = ref / f'results/{task}/B2_seed{seed}'
            with zipfile.ZipFile(base / 'results.zip') as z:
                require(z.testzip() is None, 'Results CRC failure')
                m = json.loads(z.read('run_metadata.json'))
                cfg = m['config']
                expected = dict(backbone='bert-base-uncased', revision='86b5e0934494bd15c9632b12f734a8a67f723594',
                                seed=seed, lr=2e-5, batch_size=8, accumulation=2, epochs=8, patience=2,
                                max_length=128, layer=-1, smoke=False, allow_cpu=False, fallback='expression', log_every_batches=20)
                require(cfg == expected, 'Full config differs from Week 6 BERT template')
                require((m['task'], m['model'], m['seed']) == (task, 'B2', seed), 'Identity mismatch')
                require(json.loads(z.read('split_manifest.json')) == manifest, 'Manifest mismatch')
                require(set(m['actual_split_ids']) == {'train', 'dev'}, 'Internal test loaded')
                frame = pd.read_csv(io.BytesIO(z.read('predictions.tsv')), sep='\t', dtype={'context_id': str})
                require(frame.context_id.tolist() == expected_ids, 'Full dev order/coverage mismatch')
                for j, label in enumerate(m['output_order']):
                    require(np.isfinite(frame['pred_' + label]).all(), 'Nonfinite predictions')
                    require(np.allclose(frame['gold_' + label], [byid[i]['labels'][j] for i in expected_ids]), 'Source labels differ')
                require(frame['context'].tolist() == [byid[i]['context'] for i in expected_ids], 'Source contexts differ')
                measured, _ = evaluate(frame, task)
                stored = json.loads(z.read('metrics.json'))
                # Historical exports predate the added MAE field; preserve their schema.
                comparable = json.loads(json.dumps(measured))
                for label in m['output_order']:
                    if 'mae' not in stored['outputs'][label]:
                        comparable['outputs'][label].pop('mae')
                compare_metrics(comparable, stored)
                mapping = json.loads((base / 'MODEL_ARCHIVE.json').read_text(encoding='utf-8'))
                maps.append(mapping)
                runs.append(dict(task=task, model='B2', seed=seed, status='REUSABLE_ON_USER_SELECTED_SPLIT_ONLY',
                                 dev_rows=len(frame), config_matches=True, manifest_matches=True, metrics_recomputed=True,
                                 checkpoint_archive=mapping['archive'].replace('\\', '/'), checkpoint_prefix=mapping['prefix'],
                                 checkpoint_sha256=mapping['best_pt_sha256'], test_loaded=False,
                                 inference_replayed_this_task=False, saved_version_url=None,
                                 device=m['device'], packages=m['packages'], metrics=measured))
        archive = ref / maps[0]['archive'].replace('\\', '/')
        with archive.open('rb') as f:
            require(digest_stream(f) == maps[0]['archive_sha256'], 'Model bundle hash mismatch')
        with zipfile.ZipFile(archive) as z:
            for mapping in maps:
                with z.open(mapping['prefix'] + 'best.pt') as f:
                    require(digest_stream(f) == mapping['best_pt_sha256'], 'Best checkpoint hash mismatch')
        print('PASS existing full results and model hashes:', task, 'B2 seeds43/44', flush=True)
    result = dict(verified_on='2026-12-13', status='FOUR_BERT_FULL_RUNS_REUSABLE_FOR_504_231',
                  team_plan_505_236_satisfied=False, remaining_full_runs=['RoBERTa NN B2 seed42', 'RoBERTa NN B2 seed43', 'RoBERTa NN B2 seed44'],
                  saved_version_urls_still_missing=True, runs=runs)
    Path(__file__).with_name('EXISTING_FULL_VERIFICATION.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
