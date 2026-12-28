"""Dev-only ensemble and descriptive slices; reuse frozen recipe and scorers."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import tempfile
import zipfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'scripts/week8/cuong'),
               str(ROOT/'scripts/week6/cuong')]
from build_test_tables import load_export, manifest_identity, write_csv
from compare_backbones import inspect_bundle
from compartment.data import SCHEMAS, load_records
from compartment.metrics import _paired_systems, evaluate

SEEDS = (42, 43, 44)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def average(frames, task):
    if set(frames) != set(SEEDS):
        raise ValueError('Exactly seeds42/43/44 are required')
    reference = frames[42]
    for seed, frame in frames.items():
        if set(frame['seed']) != {seed} or set(frame['model']) != set(reference['model']):
            raise ValueError('Training seed/model differs from its source slot')
        _paired_systems(reference, frame, task)
        if frame.context_id.tolist() != reference.context_id.tolist():
            raise ValueError('Seed ID order differs')
        for column in ('fallback_reason', 'alignment_status', 'spans', 'truncated'):
            if not reference[column].astype('string').fillna('').equals(frame[column].astype('string').fillna('')):
                raise ValueError('Seed preprocessing differs: '+column)
    mean = reference.copy()
    for output in SCHEMAS[task]['labels']:
        mean['pred_'+output] = np.mean([frames[s]['pred_'+output].to_numpy(float) for s in SEEDS], axis=0)
    mean['seed'] = 'mean3'
    return mean


def thresholds(train_records, task):
    result = {}
    for j, output in enumerate(SCHEMAS[task]['labels']):
        values = [r['annotation_std'][j] for r in train_records if r['annotation_std'][j] is not None]
        if not values:
            raise ValueError('No finite train annotation Std: '+output)
        result[output] = float(np.quantile(values, .75))
    return result


def separation(record):
    if record['spans'] is None:
        return 'unresolved'
    first, second = record['spans']
    gap = record['context'][first[1]:second[0]]
    return 'separated' if re.search(r'\w', gap) else 'adjacent'


def masks(frame, records, task, output, threshold):
    if frame.context_id.tolist() != [r['context_id'] for r in records]:
        raise ValueError('Records and dev predictions are not identically ordered')
    fallback = frame.fallback_reason.astype('string').fillna('').str.len().gt(0).to_numpy()
    short = np.array([len(r['context'].split()) < 8 for r in records])
    index = SCHEMAS[task]['labels'].index(output)
    std = np.array([np.nan if r['annotation_std'][index] is None else r['annotation_std'][index] for r in records])
    groups = [('overall', 'all', np.ones(len(frame), dtype=bool)),
              ('fallback', 'yes', fallback), ('fallback', 'no', ~fallback),
              ('words_lt8', 'yes', short), ('words_lt8', 'no', ~short),
              ('annotation_std', 'high', np.isfinite(std) & (std >= threshold)),
              ('annotation_std', 'below', np.isfinite(std) & (std < threshold)),
              ('annotation_std', 'missing', ~np.isfinite(std))]
    if task == 'pv':
        values = np.array([separation(r) for r in records])
        groups += [('pv_separation', v, values == v) for v in ('separated', 'adjacent', 'unresolved')]
    for axis in {g[0] for g in groups}:
        if not np.all(np.sum([m for a, _, m in groups if a == axis], axis=0) == 1):
            raise ValueError('Group axis is not a complete disjoint partition: '+axis)
    return groups


def point_rows(frame, task, model, seed):
    scores = evaluate(frame, task)[0]['outputs']
    return [dict(task=task, model=model, system=str(seed), output=o, rows=len(frame),
                 expressions=int(frame.target.nunique()), fallback_rows=int(frame.fallback_reason.astype('string').fillna('').str.len().gt(0).sum()),
                 spearman=v['spearman']['value'], rmse=v['rmse'], mae=v['mae']) for o, v in scores.items()]


def grouped_rows(frame, records, train_records, task):
    rows, cuts = [], thresholds(train_records, task)
    for output in SCHEMAS[task]['labels']:
        for axis, level, selected in masks(frame, records, task, output, cuts[output]):
            subset = frame.loc[selected]
            values = evaluate(subset, task)[0]['outputs'][output]
            rows.append(dict(task=task, model='B2', system='mean3', output=output, axis=axis, level=level,
                rows=len(subset), expressions=int(subset.target.nunique()), valid=values['n_valid'],
                spearman=values['spearman']['value'], spearman_reason=values['spearman']['reason'],
                rmse=values['rmse'], mae=values['mae']))
    return rows, cuts


def raw_split(data_zip, task, policy):
    with zipfile.ZipFile(data_zip) as archive:
        names = archive.namelist()
        def member(name):
            hits = [n for n in names if Path(n).name == name]
            if len(hits) != 1:
                raise ValueError('Expected one raw member: '+name)
            return archive.read(hits[0])
        manifest = json.loads(member(f'split_manifest_{task}.json'))
        raw = member(f'en-{task}-train.tsv')
    if (manifest_identity(manifest) != policy['reference_manifests'][task]
            or hashlib.sha256(raw).hexdigest() != manifest['source_sha256']):
        raise ValueError('Raw source or frozen manifest differs')
    allowed = set(manifest['partitions']['train']) | set(manifest['partitions']['dev'])
    reader = csv.DictReader(io.StringIO(raw.decode('utf-8-sig')), delimiter='\t')
    # Test rows are filtered before label parsing/alignment; no test metrics or predictions are loaded.
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory)/f'{task}.tsv'
        with path.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=reader.fieldnames, delimiter='\t')
            writer.writeheader()
            writer.writerows(r for r in reader if r['ContextID'] in allowed)
        records = load_records(path, task)
    return manifest, {s: [r for r in records if r['context_id'] in set(manifest['partitions'][s])]
                      for s in ('train', 'dev')}


def check_raw(frame, records, task):
    if frame.context_id.tolist() != [r['context_id'] for r in records]:
        raise ValueError('Dev source ID/order differs')
    for col, key in [('context', 'context'), ('target', 'target'), ('part1', 'part1'), ('part2', 'part2'), ('alignment_status', 'alignment_status')]:
        if frame[col].tolist() != [r[key] for r in records]:
            raise ValueError('Raw dev identity/text differs: '+col)
    for j, output in enumerate(SCHEMAS[task]['labels']):
        if not np.array_equal(frame['gold_'+output], [r['labels'][j] for r in records]):
            raise ValueError('Raw dev gold differs: '+output)
        if not np.allclose(frame['annotation_std_'+output], [np.nan if r['annotation_std'][j] is None else r['annotation_std'][j] for r in records], equal_nan=True, atol=1e-12, rtol=0):
            raise ValueError('Raw annotation Std differs: '+output)


def analyze(bundles, data_zip, final_nn, output):
    if output.exists():
        raise ValueError('Choose a new output directory')
    policy = json.loads((ROOT/'scripts/week8/cuong/protocol.json').read_text(encoding='utf-8'))
    legacy = json.loads((ROOT/'scripts/week7/cuong/protocol.json').read_text(encoding='utf-8'))
    if digest(ROOT/'plan/recipe_final.md') != policy['recipe_sha256']:
        raise ValueError('Recipe changed; review before analysis')
    points, groups, evidence, cuts, coverage, final_parity = [], [], [], {}, {}, {}
    for task, model in [('nn', 'B1'), ('nn', 'B2'), ('pv', 'B2')]:
        manifest, records = raw_split(data_zip, task, policy)
        frames = {}
        family = policy['chosen_backbones'][task]
        for seed in SEEDS:
            path = bundles/f'{task.upper()}_{family}_{model}_seed{seed}_full_results.zip'
            run = inspect_bundle(path, legacy, expected=(task, family, seed), expected_model=model)
            if run['manifest'] != manifest:
                raise ValueError('Grid and raw frozen manifests differ')
            cfg = dict(policy['fixed_config'], seed=seed, backbone=policy['backbones'][family]['name'], revision=policy['backbones'][family]['revision'])
            if run['meta']['config'] != cfg:
                raise ValueError('Grid config differs from approved week8 recipe')
            check_raw(run['frame'], records['dev'], task)
            evidence.append(dict(task=task, model=model, seed=seed, filename=path.name, bytes=path.stat().st_size,
                                 sha256=digest(path), source='week7 grid version1; not a final-run certificate'))
            if task == 'nn' and model == 'B1' and seed in (42, 43):
                current_path = final_nn/f'NN_DeBERTaV3_B1_seed{seed}_full_results.zip'
                current = load_export(current_path, 'dev', (task, model, seed), policy)
                _paired_systems(run['frame'], current['frame'], task)
                cols = ['pred_'+o for o in SCHEMAS[task]['labels']]
                gap = float(np.max(np.abs(run['frame'][cols].to_numpy()-current['frame'][cols].to_numpy())))
                if gap > 1e-12 or run['meta']['best_epoch'] != current['meta']['best_epoch']:
                    raise ValueError('Grid and final NN dev differ')
                final_parity[str(seed)] = dict(final_filename=current_path.name, final_sha256=digest(current_path),
                    maximum_prediction_gap=gap, rows=len(current['frame']), verification_scope='Dev prediction/epoch parity; checkpoint identity recorded separately in artifacts.json')
                run = current
            frames[seed] = run['frame']
            points += point_rows(frames[seed], task, model, seed)
        mean = average(frames, task)
        points += point_rows(mean, task, model, 'mean3')
        if model == 'B2':
            rows, threshold = grouped_rows(mean, records['dev'], records['train'], task)
            groups += rows; cuts[task] = threshold
            coverage[task] = dict(train_rows=len(records['train']), dev_rows=len(records['dev']),
                train_alignment=dict(pd.Series([r['alignment_status'] for r in records['train']]).value_counts().sort_index()),
                dev_alignment=dict(pd.Series([r['alignment_status'] for r in records['dev']]).value_counts().sort_index()))
    audit = dict(version='week9-cuong-dev-v1', analyzer_sha256=digest(Path(__file__)), recipe_sha256=policy['recipe_sha256'],
        internal_test_evaluated=False, inputs=evidence, nn_final_dev_parity=final_parity,
        annotation_std_rule='>= train-only output-specific 75th percentile; descriptive convention, not a group-approved threshold',
        annotation_std_thresholds=cuts, words_rule='len(context.split()) < 8',
        pv_separation_rule='word character between unique verb/particle spans; ambiguous/missing unresolved',
        grouping_system='B2 mean3, current Dat dev reference; G3 primary/backup not verified',
        coverage=coverage, dev_metric_rows=len(points), group_rows=len(groups),
        limitations=['This analysis checks dev data; checkpoint file identity is recorded separately in artifacts.json',
                     'No causal claims; overlapping axes, small subgroups, no slice significance tests',
                     'PREDICT checkpoint replay is a separate observed run'])
    output.mkdir(parents=True)
    write_csv(output/'dev_metrics.csv', points)
    write_csv(output/'groups.csv', groups)
    # Convert NumPy integer counts without changing JSON null/finite policies.
    (output/'analysis.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False,
        default=lambda v: int(v) if isinstance(v, np.integer) else float(v))+'\n', encoding='utf-8', newline='\n')
    print('DEV_ANALYSIS_READY', len(points), 'metric rows;', len(groups), 'slice rows; no test evaluation')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundles', type=Path, required=True)
    parser.add_argument('--data-zip', type=Path, required=True)
    parser.add_argument('--final-nn', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    analyze(args.bundles, args.data_zip, args.final_nn, args.output)
