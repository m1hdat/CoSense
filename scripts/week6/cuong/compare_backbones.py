"""Week-6 B2 backbone comparisons, gated by explicit reference manifests.

The default protocol uses the user-selected Dat NN504/PV231 bundle. Inputs from
other splits cannot become evidence or an automatic recipe_final.md decision.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import io
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys
import zipfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT/'src')]
from compare import _read_system_bundle, markdown
from compartment.metrics import _paired_systems, compare_systems_multiseed, evaluate


def file_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inspect_bundle(path, policy, reference=None, expected=None, source_url=None, saved_version_url=None,
                   expected_model='B2'):
    path = Path(path)
    with zipfile.ZipFile(path) as archive:
        if sum(item.file_size for item in archive.infolist()) > 20_000_000:
            raise ValueError('Use a small results ZIP, not a model/complete archive')
        if archive.testzip() is not None:
            raise ValueError('Results ZIP CRC failure')
        manifest = json.loads(archive.read('split_manifest.json'))
        history = pd.read_csv(io.BytesIO(archive.read('training_history.csv')))
    meta, published, frame = _read_system_bundle(path)
    task, seed = meta['task'], meta['seed']
    if task not in policy['partitions'] or type(seed) is not int or seed not in policy['training_seeds']:
        raise ValueError('Unexpected task/training seed')
    if expected_model not in {'B1', 'B2'} or meta['model'] != expected_model:
        raise ValueError('Expected only '+expected_model)
    cfg = meta['config']
    family = next((name for name, item in policy['backbones'].items() if item['name'] == cfg.get('backbone')), None)
    if family is None:
        raise ValueError('Unexpected backbone')
    key = (task, family, seed)
    if expected is not None and key != expected:
        raise ValueError('Bundle identity differs from input slot')
    partitions = manifest['partitions']
    expected_sizes = policy['partitions'][task]
    if manifest['task'] != task or set(partitions) != set(expected_sizes):
        raise ValueError('Unexpected manifest task/partitions')
    if {name: len(ids) for name, ids in partitions.items()} != expected_sizes:
        raise ValueError('Wrong split; expected '+str(expected_sizes))
    all_ids = [str(cid) for ids in partitions.values() for cid in ids]
    if len(all_ids) != len(set(all_ids)):
        raise ValueError('Manifest partition overlap/duplicates')
    actual_ids = meta.get('actual_split_ids', {})
    if set(actual_ids) != {'train', 'dev'}:
        raise ValueError('Expected full train/dev only; test must stay closed')
    for split in ['train', 'dev']:
        if list(map(str, actual_ids[split])) != list(map(str, partitions[split])):
            raise ValueError('Metadata '+split+' order/coverage differs from manifest')
    if set(frame.context_id.astype(str)) != set(map(str, partitions['dev'])):
        raise ValueError('Prediction IDs do not cover full dev')
    for column, value in [('task', task), ('split', 'dev'), ('model', expected_model), ('seed', seed)]:
        if column not in frame or frame[column].isna().any() or set(frame[column]) != {value}:
            raise ValueError('Prediction identity mismatch: '+column)
    for name, value in policy['fixed_config'].items():
        if name not in cfg or cfg[name] != value:
            raise ValueError('Fixed config mismatch: '+name)
    if cfg.get('init_train_mean_bias'):
        raise ValueError('Bias variant is not the B2 reference recipe')
    revision = cfg.get('revision', '')
    pinned = policy['backbones'][family]['revision']
    if not isinstance(revision, str) or len(revision) < 7 or not pinned.startswith(revision):
        raise ValueError('Backbone revision differs from pinned protocol')
    resolved = meta.get('model_revision_resolved')
    if resolved is not None and resolved != pinned:
        raise ValueError('Resolved backbone revision differs from pinned protocol')
    epochs = pd.to_numeric(history['epoch'], errors='coerce')
    selected = history.loc[epochs == meta['best_epoch']]
    if (len(selected) != 1 or not np.isfinite(epochs).all() or epochs.duplicated().any()
            or len(history) > cfg['epochs']):
        raise ValueError('Invalid checkpoint epoch/history')
    spearman = pd.to_numeric(history['dev_spearman'], errors='coerce')
    if np.isfinite(spearman).any():
        chosen = float(selected['dev_spearman'].iloc[0])
        if not np.isfinite(chosen) or not np.isclose(chosen, spearman.max(), atol=1e-12, rtol=0):
            raise ValueError('Checkpoint was not selected by dev Spearman')
    else:
        rmse = pd.to_numeric(history['dev_rmse'], errors='coerce')
        if not np.isclose(float(selected['dev_rmse'].iloc[0]), rmse.min(), atol=1e-12, rtol=0):
            raise ValueError('Invalid fallback checkpoint selection')
    _paired_systems(frame, frame, task)  # finite labels/predictions and full row identity
    evaluation = evaluate(frame, task)[0]
    metrics = evaluation['outputs']
    # The exported rows must come from the selected checkpoint, not merely
    # agree with their own metrics.json while metadata names another epoch.
    score = evaluation['mean_valid_output_spearman']
    recorded_score = float(selected['dev_spearman'].iloc[0])
    if ((score is None and np.isfinite(recorded_score)) or
            (score is not None and not np.isclose(score, recorded_score, atol=1e-12, rtol=0))):
        raise ValueError('Exported Spearman differs from selected checkpoint history')
    mean_rmse = float(np.mean([value['rmse'] for value in metrics.values()]))
    if not np.isclose(mean_rmse, float(selected['dev_rmse'].iloc[0]), atol=1e-12, rtol=0):
        raise ValueError('Exported RMSE differs from selected checkpoint history')
    missing_metrics = []
    for output, values in metrics.items():
        saved = published['outputs'][output]
        for metric in ['spearman', 'rmse', 'mae', 'delta_mae_macro']:
            if metric not in saved:
                if metric in ['spearman', 'rmse']:
                    raise ValueError('Published primary metric missing')
                missing_metrics.append(output+'/'+metric); continue
            a, b = values[metric], saved[metric]
            if metric == 'spearman':
                a, b = a['value'], b['value']
            if (a is None) != (b is None) or a is not None and not np.isclose(a, b, atol=1e-12, rtol=0):
                raise ValueError('Published metric recomputation differs: '+metric)
    if reference is not None:
        if manifest != reference['manifest']:
            raise ValueError('Full manifest differs from explicit reference')
        _paired_systems(frame, reference['frame'], task)
        ignore = {'seed', 'backbone', 'revision'}
        if ({k: v for k, v in cfg.items() if k not in ignore} !=
                {k: v for k, v in reference['meta']['config'].items() if k not in ignore}):
            raise ValueError('Non-backbone recipe differs from reference')
    source = dict(filename=path.name, sha256=file_digest(path), task=task, family=family, seed=seed,
        config=cfg, packages=meta.get('packages'), python=meta.get('python'), device=meta.get('device'),
        seconds=meta.get('elapsed_seconds_this_invocation'), best_epoch=meta['best_epoch'],
        preprocessing=meta.get('preprocessing'), saved_version_url=saved_version_url, source_url=source_url,
        recomputed_missing_published_metrics=missing_metrics)
    return dict(key=key, path=path, meta=meta, manifest=manifest, frame=frame, source=source)


def candidate_decision(result, seeds):
    if result is None or result['training_seeds'] != seeds:
        return dict(passes=False, reason='insufficient_paired_seeds')
    positive = all(v['spearman']['gain'] is not None and v['spearman']['gain'] > 0
                   for item in result['per_seed'] for v in item['comparison']['outputs'].values())
    rho = [metrics['spearman'] for metrics in result['outputs'].values()]
    errors = [metrics['rmse'] for metrics in result['outputs'].values()]
    complete = all(v['invalid_replicates'] == 0 and v['valid_replicates'] > 0
                   and v['ci95'] is not None for v in rho+errors)
    positive_ci = any(v['ci95'] is not None and v['ci95'][0] > 0 for v in rho)
    harm = any(v['ci95'] is not None and v['ci95'][1] < 0 for v in errors)
    passed = positive and complete and positive_ci and not harm
    mean = float(np.mean([v['a'] for v in rho])) if all(v['a'] is not None for v in rho) else None
    return dict(passes=passed, reason='passes_rule' if passed else 'rule_not_satisfied',
        positive_every_output_every_seed=positive, complete_bootstrap=complete,
        positive_pooled_spearman=positive_ci, significant_rmse_harm=harm, mean_spearman=mean)


def choose_backbone(decisions):
    passed = {name: value for name, value in decisions.items() if value['passes']}
    if not passed:
        return dict(recommendation='BERT', reason='no_eligible_candidate_or_insufficient_evidence')
    ranked = sorted(passed, key=lambda name: passed[name]['mean_spearman'], reverse=True)
    if len(ranked) > 1 and np.isclose(passed[ranked[0]]['mean_spearman'], passed[ranked[1]]['mean_spearman'], atol=1e-12, rtol=0):
        return dict(recommendation='BERT', reason='candidate_tie_requires_group_review')
    return dict(recommendation=ranked[0], reason='candidate_passes_and_has_highest_mean_spearman')


def calculate(pairs, task, bootstrap, sources):
    result = compare_systems_multiseed(pairs, task, bootstrap['replicates'], bootstrap['seed'])
    result['sources'] = sources
    return result


def write_metrics_csv(comparisons, path):
    """Export only aggregate numbers; no context, labels or predictions."""
    with Path(path).open('w', newline='') as file:
        writer = csv.writer(file, lineterminator='\n')
        writer.writerow(['task', 'candidate', 'training_seed', 'output', 'metric',
                         'a', 'b', 'gain', 'ci95_low', 'ci95_high',
                         'valid_replicates', 'invalid_replicates', 'conclusion'])
        for (task, family), result in sorted(comparisons.items()):
            rows = [(item['training_seed'], item['comparison']) for item in result['per_seed']]
            rows.append(('pooled', result))
            for seed, comparison in rows:
                for output, metrics in comparison['outputs'].items():
                    for metric, value in metrics.items():
                        interval = value['ci95'] or [None, None]
                        writer.writerow([task, family, seed, output, metric, value['a'], value['b'],
                            value['gain'], *interval, value['valid_replicates'],
                            value['invalid_replicates'], value['conclusion']])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--protocol', type=Path, default=Path(__file__).with_name('protocol.json'))
    parser.add_argument('--scan', nargs='*', type=Path, default=[])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--report', type=Path, default=ROOT/'reports/week6/backbone.md')
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('workers must be positive')
    policy_bytes = args.protocol.read_bytes()
    policy = json.loads(policy_bytes); inputs = json.loads(args.inputs.read_text())
    if args.output.exists():
        parser.error('Output directory already exists; use a new directory')
    args.output.mkdir(parents=True)
    (args.output/'PROTOCOL.json').write_bytes(policy_bytes)
    refs, catalog, rejected, reference_errors = {}, {}, [], {}
    base = args.inputs.parent
    def resolve(value):
        path = Path(value); return path if path.is_absolute() else base/path
    for task in policy['partitions']:
        value = inputs.get('reference_bundles', {}).get(task)
        if not value:
            reference_errors[task] = 'Explicit selected-split BERT B2 seed42 reference bundle not supplied'; continue
        try:
            ref_path = resolve(value)
            ref = inspect_bundle(ref_path, policy, expected=(task, 'BERT', 42))
            pinned_manifest = policy.get('reference_manifests', {}).get(task)
            with zipfile.ZipFile(ref_path) as archive:
                if pinned_manifest and hashlib.sha256(archive.read('split_manifest.json')).hexdigest() != pinned_manifest:
                    raise ValueError('Reference manifest differs from pinned protocol')
            refs[task] = ref; catalog[ref['key']] = ref
        except (ValueError, KeyError, OSError, zipfile.BadZipFile) as error:
            reference_errors[task] = str(error)
    candidates = [(resolve(item['path']), (item['task'], item['family'], item['seed']),
                   item.get('source_url'), item.get('saved_version_url'), True)
                  for item in inputs['runs'] if item.get('path')]
    for directory in args.scan:
        candidates += [(p, None, None, None, False) for p in sorted(directory.rglob('*results*.zip'))]
    ambiguous = set()
    for path, expected, url, saved_url, explicit in candidates:
        try:
            item = inspect_bundle(path, policy, expected=expected, source_url=url, saved_version_url=saved_url)
            task = item['key'][0]
            if task not in refs:
                raise ValueError('Cannot compare without explicit selected-split reference')
            item = inspect_bundle(path, policy, reference=refs[task], expected=expected,
                                  source_url=url, saved_version_url=saved_url)
            key = item['key']
            if key in catalog and catalog[key]['source']['sha256'] != item['source']['sha256']:
                ambiguous.add(key); raise ValueError('Multiple different bundles for one slot; supply only the intended run')
            catalog[key] = item
        except (ValueError, KeyError, OSError, zipfile.BadZipFile) as error:
            rejected.append(dict(filename=path.name, explicit=explicit, reason=str(error)))
    for key in ambiguous:
        catalog.pop(key, None)
    jobs = []
    for task in policy['partitions']:
        for family in ['RoBERTa', 'DeBERTaV3']:
            seeds = [s for s in policy['training_seeds'] if (task, 'BERT', s) in catalog and (task, family, s) in catalog]
            if seeds:
                pairs = [(catalog[task, family, s]['frame'], catalog[task, 'BERT', s]['frame']) for s in seeds]
                sources = [{name: catalog[task, f, s]['source'] for name, f in [('a', family), ('b', 'BERT')]} for s in seeds]
                jobs.append((task, family, pairs, sources))
    comparisons = {}
    if jobs:
        if args.workers == 1:
            for task, family, pairs, sources in jobs:
                comparisons[task, family] = calculate(pairs, task, policy['bootstrap'], sources)
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                futures = {(task, family): pool.submit(calculate, pairs, task, policy['bootstrap'], sources)
                           for task, family, pairs, sources in jobs}
                for key, future in futures.items():
                    comparisons[key] = future.result()
        for (task, family), result in comparisons.items():
            (args.output/f'{task}_{family}_vs_BERT.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
            print('Completed:', task, family, flush=True)
    write_metrics_csv(comparisons, args.output/'comparison_metrics.csv')
    decisions, recommendations = {}, {}
    for task in policy['partitions']:
        decisions[task] = {family: candidate_decision(comparisons.get((task, family)), policy['training_seeds'])
                           for family in ['RoBERTa', 'DeBERTaV3']}
        recommendations[task] = choose_backbone(decisions[task])
    slots = [dict(task=task, family=family, seed=seed,
        status='validated' if (task, family, seed) in catalog else 'missing_or_rejected',
        source=catalog[task, family, seed]['source'] if (task, family, seed) in catalog else None)
        for task in policy['partitions'] for family in policy['backbones'] for seed in policy['training_seeds']]
    summary = dict(protocol=policy['version'], policy_sha256=hashlib.sha256(policy_bytes).hexdigest(), slots=slots,
        analysis_environment=dict(python=platform.python_version(), numpy=np.__version__,
                                  pandas=pd.__version__, scipy=version('scipy')),
        reference_errors=reference_errors, rejected=rejected, decisions=decisions, recommendations=recommendations,
        validated_slots=len(catalog), required_slots=len(slots), recipe_final_written=False,
        deadline_evidence_verified=False, pr_review_complete=False)
    (args.output/'STATUS.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    lines = ['# Week6 — so backbone B2', '', f"Protocol: `{policy['version']}`; chỉ dùng split đã khóa trong protocol, không lấy giao ID.",
        f"Scope: {policy['scope']}. {policy.get('plan_difference', '')}",
        'Người dùng chọn dataset Đạt ngày17/12/2026; không trộn số liệu canonical505/236 vào bảng này.',
        'Quy tắc ghi trước phép tính CI mới: Spearman dương mọi output/mọi seed; pooled CI dương ít nhất một output; không có RMSE CI hoàn toàn âm.',
        'Diễn giải NN bảo thủ theo từng output cần nhóm review. Đây không phải preregistration trước mọi kết quả: reports tuần5 đã được đọc.',
        f"Bootstrap {policy['bootstrap']['replicates']:,} draws/RNG{policy['bootstrap']['seed']}, conditional on fixed fitted seeds; exploratory/unadjusted.",
        'Không ghi recipe_final.md hoặc xác nhận thời điểm chạy trước hạn GPU. Giữ internal test đóng.', '',
        '## Đầu vào', '', '| Task | Backbone | Seed | Trạng thái |', '|---|---|---:|---|']
    lines += [f"| {r['task'].upper()} | {r['family']} | {r['seed']} | {r['status']} |" for r in slots]
    lines += ['', '## Mean dev Spearman và sample SD qua training seeds', '',
        '| Task | Backbone | Output | Mean | Sample SD | Seeds |', '|---|---|---|---:|---:|---|']
    for task in policy['partitions']:
        for family in policy['backbones']:
            available = [catalog[task, family, s] for s in policy['training_seeds'] if (task, family, s) in catalog]
            if not available:
                continue
            for output in ['ModAvg', 'HeadAvg'] if task == 'nn' else ['Avg']:
                values = [evaluate(r['frame'], task)[0]['outputs'][output]['spearman']['value'] for r in available]
                if all(v is not None for v in values):
                    deviation = f'{np.std(values, ddof=1):.6f}' if len(values)>1 else 'NA'
                    lines += [f"| {task.upper()} | {family} | {output} | {np.mean(values):.6f} | {deviation} | {','.join(str(r['key'][2]) for r in available)} |"]
    lines += ['', '## Đề xuất theo dữ liệu đã xác minh', '',
        '| Task | Candidate | Dương mọi output/seed | CI Spearman dương | Bootstrap đầy đủ | RMSE harm | Đạt |',
        '|---|---|---|---|---|---|---|']
    for task, candidates_for_task in decisions.items():
        for family, value in candidates_for_task.items():
            fields = ['positive_every_output_every_seed', 'positive_pooled_spearman',
                      'complete_bootstrap', 'significant_rmse_harm', 'passes']
            lines += ['| '+' | '.join([task.upper(), family]+[str(value.get(k, 'NA')) for k in fields])+' |']
    lines += ['']
    for task, value in recommendations.items():
        lines += [f"- {task.upper()}: **{value['recommendation']}** — `{value['reason']}`. Đây là đề xuất, chưa phải recipe được nhóm phê duyệt."]
    lines += ['', '## Bảng từng seed và CI gộp', '']
    for task in policy['partitions']:
        for family in ['RoBERTa', 'DeBERTaV3']:
            result = comparisons.get((task, family))
            lines += [f'### {task.upper()} {family}–BERT', '']
            if result is None:
                for output in ['ModAvg', 'HeadAvg'] if task == 'nn' else ['Avg']:
                    lines += [f'- {output}: seeds42/43/44 và pooled **chưa chấm**; thiếu cặp artifacts cùng reference.']
                lines += ['']; continue
            for item in result['per_seed']:
                lines += [f"Seed{item['training_seed']}:", '', markdown(item['comparison'])]
            lines += ['Pooled (chỉ các seeds đã có; thiếu3 seed không đủ điều kiện đổi backbone):', '', markdown(result)]
    lines += ['## Blockers', '']
    lines += [f'- Reference {task}: {reason}' for task, reason in reference_errors.items()]
    lines += [f'- Đã loại {len(rejected)} file không đủ contract; chi tiết filename/reason ở STATUS.json (local).',
        '- Chỉ dùng source/version và manifest thuộc scope người dùng đã chọn trong protocol; không trộn hai split.',
        '- Dataset version1 là bằng chứng nguồn; saved notebook versions chưa có đầy đủ, không suy đoán URL hoặc ngày train.',
        '- Rule không tự chứng nhận hạn chạy GPU hoặc PR/review; không gia hạn deadline thay nhóm.', '',
        'Tóm tắt bàn giao: [Cuong.md](Cuong.md).']
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text('\n'.join(lines)+'\n')
    print('Validated:', len(catalog), '/', len(slots), flush=True)


if __name__ == '__main__':
    main()
