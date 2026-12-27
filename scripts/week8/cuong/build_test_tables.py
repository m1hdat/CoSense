"""Audit final dev/test result pairs and report the available week-8 matrix.

Accept results-only ZIPs, never complete/model ZIPs. Partial tables explicitly
show their fitted seeds and cannot certify the twelve-run matrix as complete.
"""
import argparse
import csv
import hashlib
import io
from importlib.metadata import version
import json
from pathlib import Path
import sys
from urllib.parse import parse_qs, urlparse
import zipfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT/'src')]
from compare import _read_system_bundle
from compartment.data import SCHEMAS
from compartment.metrics import _paired_systems, compare_systems_multiseed, evaluate

METRICS = ['spearman', 'rmse', 'mae', 'delta_mae', 'mae_macro']


def sha(data):
    return hashlib.sha256(data).hexdigest()


def manifest_identity(manifest):
    return sha(json.dumps(manifest, sort_keys=True, ensure_ascii=False,
                          separators=(',', ':')).encode('utf-8'))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def saved_version(url):
    parsed = urlparse(url or '')
    value = parse_qs(parsed.query).get('scriptVersionId', [''])[0]
    return (parsed.scheme == 'https' and parsed.netloc in {'kaggle.com', 'www.kaggle.com'}
            and len(parsed.path.strip('/').split('/')) >= 3
            and parsed.path.startswith('/code/') and value.isdigit() and int(value) > 0)


def check_metrics(published, observed):
    """Check published metrics, including undefined correlations and coverage."""
    if isinstance(observed, dict):
        if not isinstance(published, dict) or set(published) != set(observed):
            raise ValueError('Published metric keys differ')
        for key in observed:
            check_metrics(published[key], observed[key])
    elif isinstance(observed, (int, float)):
        if not isinstance(published, (int, float)) or not np.isclose(published, observed, atol=1e-10, rtol=1e-10):
            raise ValueError('Published metric recomputation differs')
    elif published != observed:
        raise ValueError('Published metric metadata differs')


def load_export(path, split, slot, policy):
    task, model, seed = slot
    path = Path(path)
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        expected = {'run_metadata.json', 'split_manifest.json', 'training_history.csv',
                    'metrics.json', 'predictions.tsv', 'error_analysis.tsv',
                    'target_statistics.tsv', 'error_groups.tsv'}
        if (len(names) != len(set(names)) or set(names) != expected
                or sum(item.file_size for item in archive.infolist()) > 20_000_000):
            raise ValueError('Expected a bounded results-only ZIP with eight unique members')
        if archive.testzip() is not None:
            raise ValueError('Results ZIP CRC failure')
        manifest = json.loads(archive.read('split_manifest.json'))
        history_bytes = archive.read('training_history.csv')
        history = pd.read_csv(io.BytesIO(history_bytes))
    meta, published, frame = _read_system_bundle(path)
    if (meta.get('task'), meta.get('model'), meta.get('seed')) != slot or type(meta.get('seed')) is not int:
        raise ValueError('Source slot identity differs')
    if manifest_identity(manifest) != policy['reference_manifests'][task]:
        raise ValueError('Full manifest differs from frozen Dat protocol')
    sizes = {key: len(ids) for key, ids in manifest['partitions'].items()}
    if manifest.get('task') != task or manifest.get('seed') != 42 or sizes != policy['partitions'][task]:
        raise ValueError('Wrong manifest task, split seed or partition sizes')
    all_ids = [str(cid) for ids in manifest['partitions'].values() for cid in ids]
    if len(set(all_ids)) != len(all_ids):
        raise ValueError('Manifest has duplicate/overlapping IDs')
    actual = meta.get('actual_split_ids', {})
    if set(actual) != {'train', 'dev', 'test'}:
        raise ValueError('Final run must include complete train/dev/test metadata; dev-only is not final')
    for name, ids in manifest['partitions'].items():
        if list(map(str, actual[name])) != list(map(str, ids)):
            raise ValueError('Actual split coverage/order differs from manifest')
    family = policy['chosen_backbones'][task]
    backbone = policy['backbones'][family]
    expected_cfg = dict(policy['fixed_config'], seed=seed, backbone=backbone['name'], revision=backbone['revision'])
    if meta.get('config') != expected_cfg:
        raise ValueError('Training configuration differs from locked recipe')
    for key in ['model_revision_resolved', 'tokenizer_revision_resolved']:
        if meta.get(key) is not None and meta[key] != backbone['revision']:
            raise ValueError('Resolved revision differs from locked backbone')
    for column, value in [('task', task), ('model', model), ('seed', seed), ('split', split)]:
        if column not in frame or frame[column].isna().any() or set(frame[column]) != {value}:
            raise ValueError('Prediction identity mismatch: '+column)
    if set(frame.context_id.astype(str)) != set(map(str, manifest['partitions'][split])):
        raise ValueError('Predictions do not cover the full requested split')
    _paired_systems(frame, frame, task)  # full finite labels/predictions and identity
    observed = evaluate(frame, task)[0]
    check_metrics(published, observed)
    return dict(meta=meta, manifest=manifest, frame=frame, history=history,
                history_bytes=history_bytes, metrics=observed,
                source=dict(filename=path.name, bytes=path.stat().st_size, sha256=sha(path.read_bytes())))


def inspect_pair(dev_path, test_path, slot, policy):
    dev = load_export(dev_path, 'dev', slot, policy)
    test = load_export(test_path, 'test', slot, policy)
    if (dev['meta'] != test['meta'] or dev['manifest'] != test['manifest']
            or dev['history_bytes'] != test['history_bytes']):
        raise ValueError('Dev/test metadata, manifest or training history differ')
    history, meta = dev['history'], dev['meta']
    epochs = pd.to_numeric(history['epoch'], errors='coerce')
    if (not 0 < len(history) <= policy['fixed_config']['epochs']
            or epochs.tolist() != list(range(len(history)))):
        raise ValueError('Invalid training epoch history')
    scores = pd.to_numeric(history['dev_spearman'], errors='coerce')
    selected = history.loc[epochs == meta.get('best_epoch')]
    if len(selected) != 1 or not np.isfinite(scores).any():
        raise ValueError('No valid dev-Spearman checkpoint evidence')
    best = selected.iloc[0]
    if not np.isclose(float(best['dev_spearman']), scores.max(), atol=1e-12, rtol=0):
        raise ValueError('Checkpoint was not selected by dev Spearman')
    observed = dev['metrics']
    rho = observed['mean_valid_output_spearman']
    rmse = np.mean([values['rmse'] for values in observed['outputs'].values()])
    if (rho is None or not np.isclose(rho, float(best['dev_spearman']), atol=1e-10, rtol=0)
            or not np.isclose(rmse, float(best['dev_rmse']), atol=1e-10, rtol=0)):
        raise ValueError('Dev export differs from selected checkpoint history')
    return dict(dev=dev, test=test)


def inspect_final_marker(path, test_path, slot, policy):
    """Check the optional final-run marker; model presence is exporter-reported."""
    path, test_path = Path(path), Path(test_path)
    if path.stat().st_size > 50_000:
        raise ValueError('Final-run marker exceeds 50 KB')
    marker = json.loads(path.read_text(encoding='utf-8'))
    task, model, seed = slot
    expected = dict(version='week8-final-run-v1', task=task, model=model, seed=seed,
        recipe_sha256=policy['recipe_sha256'], manifest_sha256=policy['reference_manifests'][task],
        split_rows=policy['partitions'][task], evaluate_local_test=True, smoke=False,
        refit=False, checkpoint_selection='dev_spearman', test_results_bytes=test_path.stat().st_size,
        test_results_sha256=sha(test_path.read_bytes()))
    for key, value in expected.items():
        if marker.get(key) != value:
            raise ValueError('Final-run marker mismatch: '+key)
    return dict(filename=path.name, bytes=path.stat().st_size, sha256=sha(path.read_bytes()),
        identity_recipe_test_digest_verified=True,
        best_checkpoint_present_exporter_reported=marker.get('best_checkpoint_present'),
        model_weights_independently_verified=False,
        repo_smoke_saved_version_url=marker.get('repo_smoke_saved_version_url'),
        repo_smoke_pass_independently_verified=False,
        validation_basis=marker.get('validation_basis'))


def read_catalog(inputs_path, policy):
    supplied = json.loads(inputs_path.read_text(encoding='utf-8'))
    expected = {(task, model, seed) for task in policy['chosen_backbones']
                for model in ['B1', 'B2'] for seed in policy['training_seeds']}
    catalog, missing, seen = {}, {}, set()
    for row in supplied['runs']:
        slot = row['task'], row['model'], row['seed']
        if slot not in expected or type(row['seed']) is not int or slot in seen:
            raise ValueError('Unexpected or duplicate source slot')
        seen.add(slot)
        absent = [key for key in ['dev_bundle', 'test_bundle', 'saved_version_url'] if not row.get(key)]
        if absent:
            missing[slot] = 'missing '+', '.join(absent)
            continue
        if not saved_version(row['saved_version_url']):
            raise ValueError('Use a Kaggle saved-version URL with scriptVersionId')
        paths = []
        for key in ['dev_bundle', 'test_bundle']:
            path = Path(row[key])
            path = path if path.is_absolute() else inputs_path.parent/path
            if not path.is_file():
                raise ValueError('Declared results ZIP not found: '+path.name)
            paths.append(path)
        pair = inspect_pair(*paths, slot, policy)
        pair['saved_version_url'] = row['saved_version_url']
        pair['final_run_marker'] = None
        if row.get('final_run_marker'):
            marker = Path(row['final_run_marker'])
            marker = marker if marker.is_absolute() else inputs_path.parent/marker
            pair['final_run_marker'] = inspect_final_marker(marker, paths[1], slot, policy)
        task, model, seed = slot
        reference = next((run for key, run in catalog.items() if key[0] == task), None)
        if reference is not None:
            for split in ['dev', 'test']:
                # Different training seeds are expected here; compare data/gold/text with a common seed.
                a = pair[split]['frame'].assign(seed=0)
                b = reference[split]['frame'].assign(seed=0)
                _paired_systems(a, b, task)
        catalog[slot] = pair
    for slot in expected-seen:
        missing[slot] = 'slot not supplied'
    return catalog, missing


def train_mean_baseline(pair, data_zip, task):
    """Fit once on manifest train IDs; evaluate on separately held dev/test."""
    manifest = pair['dev']['manifest']
    labels = SCHEMAS[task]['labels']
    with zipfile.ZipFile(data_zip) as archive:
        names = [name for name in archive.namelist() if Path(name).name == f'en-{task}-train.tsv']
        if len(names) != 1 or archive.getinfo(names[0]).file_size > 20_000_000:
            raise ValueError('Expected one bounded raw training TSV')
        raw = archive.read(names[0])
    if sha(raw) != manifest['source_sha256']:
        raise ValueError('Raw source does not match frozen manifest')
    train_ids = set(map(str, manifest['partitions']['train']))
    heldout = pd.concat([pair[split]['frame'] for split in ['dev', 'test']]).set_index('context_id')
    heldout_seen = set()
    seen, sums = set(), {label: [] for label in labels}
    for row in csv.DictReader(io.StringIO(raw.decode('utf-8-sig')), delimiter='\t'):
        cid = row['ContextID']
        if cid in heldout.index:
            if cid in heldout_seen:
                raise ValueError('Duplicate held-out source ID')
            heldout_seen.add(cid)
            observed = heldout.loc[cid]
            for field, source in [('target', SCHEMAS[task]['target']), ('context', 'Context'),
                                  ('part1', SCHEMAS[task]['parts'][0]), ('part2', SCHEMAS[task]['parts'][1])]:
                if field not in observed or str(observed[field]) != row[source]:
                    raise ValueError('Exported identity/text differs from raw source: '+field)
            for label in labels:
                if not np.isclose(float(row[label]), observed['gold_'+label], atol=1e-12, rtol=0):
                    raise ValueError('Exported gold differs from raw source')
        if cid not in train_ids:
            continue
        if cid in seen:
            raise ValueError('Duplicate train ID')
        seen.add(cid)
        for label in labels:
            value = float(row[label])
            if not np.isfinite(value) or not 0 <= value <= 5:
                raise ValueError('Invalid train label')
            sums[label].append(value)
    if not seen or seen != train_ids:
        raise ValueError('Missing manifest train IDs')
    if heldout_seen != set(heldout.index):
        raise ValueError('Missing held-out raw source IDs')
    means = {label: float(np.mean(values)) for label, values in sums.items()}
    frames = {}
    for split in ['dev', 'test']:
        frame = pair[split]['frame'].copy()
        frame['model'] = 'B0'
        for label, value in means.items():
            frame['pred_'+label] = value
        frames[split] = frame
    return frames, dict(method='manifest_train_mean', train_rows=len(seen), train_means=means,
                        source_sha256=sha(raw), fitted_on_dev_or_test=False,
                        raw_dev_test_gold_text_checked=True)


def point_rows(frame, task, model, backbone, seed):
    metrics = evaluate(frame, task)[0]['outputs']
    return [dict(task=task, split=frame['split'].iloc[0], model=model, backbone=backbone,
                 training_seed=seed, output=output, rows=len(frame), expressions=int(frame.target.nunique()),
                 spearman=values['spearman']['value'], rmse=values['rmse'], mae=values['mae'],
                 delta_mae=values['delta_mae_macro'],
                 mae_macro=float(frame.assign(error=(frame['gold_'+output]-frame['pred_'+output]).abs())
                                 .groupby('target').error.mean().mean()))
            for output, values in metrics.items()]


def summarize(points):
    summary = []
    for key in sorted({(r['task'], r['split'], r['model'], r['output']) for r in points}):
        rows = [r for r in points if (r['task'], r['split'], r['model'], r['output']) == key]
        for field in ['backbone', 'rows', 'expressions']:
            if len({r[field] for r in rows}) != 1:
                raise ValueError('Cannot summarize inconsistent '+field)
        row = {k: rows[0][k] for k in ['task', 'split', 'model', 'backbone', 'output', 'rows', 'expressions']}
        deterministic = row['model'] == 'B0'
        seeds = [r['training_seed'] for r in rows]
        if (deterministic and seeds != [None]) or (not deterministic and len(set(seeds)) != len(seeds)):
            raise ValueError('Repeated B0 or training seed in summary')
        row.update(seeds='deterministic' if deterministic else '/'.join(map(str, sorted(seeds))),
                   fitted_seed_count=0 if deterministic else len(seeds))
        for metric in METRICS:
            values = [r[metric] for r in rows]
            defined = all(value is not None for value in values)
            row[metric+'_mean'] = float(np.mean(values)) if defined else None
            row[metric+'_sd'] = float(np.std(values, ddof=1)) if defined and not deterministic and len(rows) > 1 else None
        summary.append(row)
    return summary


def fmt(mean, sd=None):
    if mean is None:
        return 'NA'
    return f'{mean:.6f}' if sd is None else f'{mean:.6f} ± {sd:.6f}'


def render(summary, comparisons, audit, points=()):
    sizes = '; '.join(f"{task.upper()} train/dev/test "+'/'.join(str(parts[s]) for s in ['train', 'dev', 'test'])
                      for task, parts in audit['partitions'].items())
    backbones = ', '.join(f'{task.upper()} {family}' for task, family in audit['chosen_backbones'].items())
    lines = ['# Tuần 8 — internal test B0/B1/B2', '',
             f"**Trạng thái:** {audit['state']}; {audit['accepted_final_run_pairs']}/{audit['expected_final_run_pairs']} run có cặp dev/test hợp lệ.", '',
             f'{backbones}; split Đạt: {sizes}. '
             'Không dùng test để chọn hệ/seed/recipe. [Bảng dev tuần 7](../week7/results.md) giữ riêng; '
             'dev của final runs ở CSV riêng trong output local.', '',
             'B1/B2: mean ± sample SD (ddof=1) trên đúng seeds ghi trong bảng. Một seed: SD chưa xác định. '
             'B0 fit chỉ train IDs, một predictor xác định; Spearman NA, không có SD qua seed.', '',
             '| Output | Model | Seeds | Rows / expressions | Spearman | RMSE | MAE | Delta MAE |',
             '|---|---|---|---|---:|---:|---:|---:|']
    for row in summary:
        if row['split'] == 'test':
            cells = [row['task'].upper()+'/'+row['output'], row['model'], row['seeds'], f"{row['rows']} / {row['expressions']}"]
            cells += [fmt(row[m+'_mean'], row[m+'_sd']) for m in METRICS[:4]]
            lines.append('| '+' | '.join(cells)+' |')
    if not summary:
        lines += ['', 'Chưa có final-run artifacts hợp lệ: chưa tính số test hoặc B0 test.']
    bootstrap = audit['bootstrap']
    lines += ['', '## Hiệu B2 − B1', '',
              ('Đã tính CI cho các paired seeds bên dưới. ' if comparisons else 'Chưa chạy bootstrap vì chưa có paired final runs. Cấu hình đã khóa: ')+
              f"paired expression bootstrap {bootstrap['replicates']:,} draws, RNG {bootstrap['seed']}, percentile CI95; "
              'conditional trên fitted seeds, exploratory/unadjusted. Spearman gain = B2 − B1; '
              'error gain = B1 − B2 (dương = B2 tốt hơn). Không tính metric bằng cách nối các seed.', '',
              '| Output | Paired seeds | Metric | B2 − B1 | CI95 B2 − B1 |',
              '|---|---|---|---:|---|']
    for task, comparison in comparisons.items():
        for output, values in comparison['outputs'].items():
            for metric in ['spearman', 'rmse', 'delta_mae']:
                value = values[metric]
                direction = 1 if metric == 'spearman' else -1
                effect = None if value['gain'] is None else direction*value['gain']
                ci = value['ci95']
                if ci is not None and direction < 0:
                    ci = [-ci[1], -ci[0]]
                interval = 'NA' if ci is None else '['+', '.join(fmt(v) for v in ci)+']'
                lines.append('| '+' | '.join([task.upper()+'/'+output,
                    '/'.join(map(str, comparison['training_seeds'])), metric, fmt(effect), interval])+' |')
    fitted = [row for row in points if row['model'] != 'B0']
    if fitted:
        lines += ['', '## Kết quả theo seed, dev và test riêng', '',
                  '| Output | Model | Seed | Split | Rows / expressions | Spearman | RMSE | MAE | Delta MAE |',
                  '|---|---|---|---|---|---:|---:|---:|---:|']
        for row in fitted:
            cells = [row['task'].upper()+'/'+row['output'], row['model'], str(row['training_seed']),
                     row['split'], f"{row['rows']} / {row['expressions']}"]
            cells += [fmt(row[metric]) for metric in METRICS[:4]]
            lines.append('| '+' | '.join(cells)+' |')
    if audit['sources']:
        lines += ['', '## Nguồn run', '',
                  '| Run | Saved version từ input | GPU | Phút train | Best epoch (từ 1) / epochs đã chạy |',
                  '|---|---|---|---:|---|']
        for source in audit['sources']:
            seconds = source['training_seconds']
            duration = 'Chưa có' if seconds is None else f'{seconds/60:.2f}'
            label = f"{source['task'].upper()} {source['model']} seed{source['seed']}"
            url = source['saved_version_url']
            lines.append(f"| {label} | [saved version]({url}) | {source['device']} | {duration} | "
                         f"{source['best_epoch']+1} / {source['completed_epochs']} |")
        lines += ['', 'Phút train lấy từ `elapsed_seconds_this_invocation`, không phải tổng runtime notebook. '
                  'Link do input registry cung cấp; kiểm định dạng không xác nhận nội dung saved version bằng web.']
        for source in audit['sources']:
            if source.get('final_run_marker'):
                lines += ['', f"Marker `{source['final_run_marker']['filename']}` đã kiểm identity/recipe/test ZIP; "
                          'best.pt chỉ được exporter báo hiện diện, chưa kiểm weights độc lập.']
    lines += ['', '## Nguồn và giới hạn', '',
              'Accepted = đã kiểm ZIP/manifest/config/ID/gold/text, metric recomputation và dev checkpoint history. '
              'Saved-version URL chỉ kiểm định dạng, chưa chứng minh web accessibility hoặc model-weight integrity. '
              'GPU/phút lấy nguyên từ metadata, không đo lại toàn notebook. Không load best.pt trong analyzer. '
              'Đếm cặp results hợp lệ không chứng nhận hoàn thành bàn giao model, Drive/Sheet hoặc toàn bộ tuần8.', '']
    for slot in audit['missing']:
        lines.append(f"- Thiếu {slot['task'].upper()} {slot['model']} seed{slot['seed']}: {slot['reason']}.")
    lines += ['', '[Report Cương](Cuong.md).']
    return '\n'.join(lines)+'\n'


def analyze(inputs_path, data_zip, policy, output):
    catalog, missing = read_catalog(inputs_path, policy)
    points, baselines, comparisons = [], {}, {}
    sources = []
    for (task, model, seed), pair in sorted(catalog.items()):
        for split in ['dev', 'test']:
            points += point_rows(pair[split]['frame'], task, model, policy['chosen_backbones'][task], seed)
        meta = pair['dev']['meta']
        sources.append(dict(task=task, model=model, seed=seed,
            dev=pair['dev']['source'], test=pair['test']['source'], saved_version_url=pair['saved_version_url'],
            saved_version_access_verified=False, model_weights_verified=False,
            device=meta.get('device'), training_seconds=meta.get('elapsed_seconds_this_invocation'),
            python=meta.get('python'), packages=meta.get('packages'), best_epoch=meta['best_epoch'],
            completed_epochs=len(pair['dev']['history']), preprocessing=meta.get('preprocessing'),
            final_run_marker=pair.get('final_run_marker')))
    for task in policy['chosen_backbones']:
        available = [pair for slot, pair in sorted(catalog.items()) if slot[0] == task]
        if available:
            frames, baselines[task] = train_mean_baseline(available[0], data_zip, task)
            for split, frame in frames.items():
                points += point_rows(frame, task, 'B0', 'constant', None)
        seeds = [s for s in policy['training_seeds'] if (task, 'B1', s) in catalog and (task, 'B2', s) in catalog]
        if seeds:
            pairs = [(catalog[task, 'B2', s]['test']['frame'], catalog[task, 'B1', s]['test']['frame']) for s in seeds]
            comparisons[task] = compare_systems_multiseed(pairs, task,
                replicates=policy['bootstrap']['replicates'], seed=policy['bootstrap']['seed'])
    summary = summarize(points)
    expected = len(policy['chosen_backbones'])*2*len(policy['training_seeds'])
    state = 'COMPLETE_FINAL_TEST_TABLES' if len(catalog) == expected else 'PARTIAL_FINAL_RUNS' if catalog else 'WAITING_FINAL_RUNS'
    audit = dict(version='week8-cuong-test-audit-v2', state=state,
        accepted_final_run_pairs=len(catalog), expected_final_run_pairs=expected,
        formal_week8_completion_certified=False,
        completion_scope='Result pairs and tables only; model delivery, Drive/Sheet and group sign-off are separate',
        internal_test_evaluated_this_analysis=bool(catalog), gpu_training_executed_by_analyzer=False,
        bootstrap_executed=bool(comparisons),
        final_recipe_approved=policy['final_recipe_approved'], bootstrap=policy['bootstrap'],
        partitions=policy['partitions'], chosen_backbones=policy['chosen_backbones'],
        b0=baselines, sources=sources,
        missing=[dict(task=t, model=m, seed=s, reason=reason) for (t, m, s), reason in sorted(missing.items())],
        paired_seeds={task: value['training_seeds'] for task, value in comparisons.items()},
        selection='Report only: never select model, seed or recipe using test',
        summary_rows=len(summary), point_rows=len(points), source_url_access_verified=False,
        model_weights_verified=False, recipe_sha256=policy['recipe_sha256'],
        analysis_code_sha256=sha(Path(__file__).read_bytes()), protocol=policy['version'],
        analysis_environment=dict(python=sys.version.split()[0],
                                  packages={name: version(name) for name in ['numpy', 'pandas', 'scipy']}))
    output.mkdir(parents=True)
    write_json(output/'AUDIT.json', audit)
    write_csv(output/'per_seed_metrics.csv', points)
    for split in ['dev', 'test']:
        write_csv(output/f'{split}_summary_metrics.csv', [r for r in summary if r['split'] == split])
    comparison_rows = []
    for task, comparison in comparisons.items():
        write_json(output/f'{task}_b2_vs_b1_test.json', comparison)
        records = [(row['training_seed'], row['comparison']) for row in comparison['per_seed']]+[('pooled', comparison)]
        for seed, result in records:
            for name, values in result['outputs'].items():
                for metric, value in values.items():
                    ci = value['ci95'] or [None, None]
                    comparison_rows.append(dict(task=task, split='test', training_seed=seed,
                        output=name, metric=metric, b2=value['a'], b1=value['b'], gain=value['gain'],
                        ci95_low=ci[0], ci95_high=ci[1], valid_replicates=value['valid_replicates'],
                        invalid_replicates=value['invalid_replicates'], conclusion=value['conclusion']))
    write_csv(output/'comparison_metrics.csv', comparison_rows)
    (output/'results.md').write_text(render(summary, comparisons, audit, points), encoding='utf-8')
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--data-zip', type=Path, required=True)
    parser.add_argument('--protocol', type=Path, default=HERE/'protocol.json')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        policy = json.loads(args.protocol.read_text(encoding='utf-8'))
        if (policy['evaluation_split'] != 'test' or not policy['final_recipe_approved']
                or policy['refit'] or policy['checkpoint_selection'] != 'dev_spearman'):
            raise ValueError('Require approved final-test reporting scope without refit')
        if sha((ROOT/policy['recipe_file']).read_bytes()) != policy['recipe_sha256']:
            raise ValueError('Recipe changed; review protocol before reading test')
        if args.output.exists():
            raise ValueError('Use a new output directory; never overwrite a previous analysis')
        audit = analyze(args.inputs, args.data_zip, policy, args.output)
        (args.output/'PROTOCOL.json').write_bytes(args.protocol.read_bytes())
        print(audit['state'], f"{audit['accepted_final_run_pairs']}/{audit['expected_final_run_pairs']}")
    except (ValueError, OSError, KeyError, zipfile.BadZipFile) as error:
        parser.exit(2, f'Week8 audit failed: {error}\n')


if __name__ == '__main__':
    main()
