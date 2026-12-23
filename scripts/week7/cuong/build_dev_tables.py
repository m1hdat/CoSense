"""Week7 development tables for provisional NN/PV backbone choices.

No training or internal-test evaluation. These tables do not certify final runs
or a merged recipe, and keep B0 separate from the fitted-seed sample.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT/'scripts/week6/cuong'), str(ROOT/'scripts/week5/cuong'),
                str(ROOT/'scripts'), str(ROOT/'src')]
from compare_backbones import inspect_bundle
from complete_comparisons import train_mean_baseline
from compare import markdown
from compartment.metrics import compare_systems_multiseed, evaluate

METRICS = ['spearman', 'rmse', 'mae', 'delta_mae', 'mae_macro']


def read_catalog(inputs_path, policy):
    inputs = json.loads(inputs_path.read_text())
    def resolve(value):
        path = Path(value)
        return path if path.is_absolute() else inputs_path.parent/path
    references, catalog = {}, {}
    for task, family in policy['chosen_backbones'].items():
        path = resolve(inputs['reference_bundles'][task])
        reference = inspect_bundle(path, policy, expected=(task, family, 42))
        with zipfile.ZipFile(path) as archive:
            if hashlib.sha256(archive.read('split_manifest.json')).hexdigest() != policy['reference_manifests'][task]:
                raise ValueError('Reference manifest differs from protocol')
        references[task] = reference
    for row in inputs['runs']:
        task, model, seed = row['task'], row['model'], row['seed']
        if task not in references or model not in policy['models'] or seed not in policy['training_seeds']:
            raise ValueError('Unexpected source slot')
        if row['family'] != policy['chosen_backbones'][task]:
            raise ValueError('Wrong selected backbone')
        key = task, model, seed
        if key in catalog:
            raise ValueError('Duplicate source slot')
        run = inspect_bundle(resolve(row['path']), policy, reference=references[task],
            expected=(task, row['family'], seed), expected_model=model,
            source_url=row.get('source_url'), saved_version_url=row.get('saved_version_url'))
        run['source']['model'] = model
        catalog[key] = run
    expected = {(task, model, seed) for task in policy['chosen_backbones']
                for model in policy['models'] for seed in policy['training_seeds']}
    if set(catalog) != expected:
        raise ValueError(f'Incomplete development matrix: expected {len(expected)}, received {len(catalog)}')
    return catalog


def point_rows(frame, task, model, family, seed):
    result = evaluate(frame, task)[0]['outputs']
    rows = []
    for output, values in result.items():
        macro = frame.assign(error=(frame['gold_'+output]-frame['pred_'+output]).abs()).groupby('target').error.mean().mean()
        rows.append(dict(task=task, split='dev', backbone=family, model=model, training_seed=seed,
            output=output, rows=len(frame), targets=int(frame.target.nunique()),
            spearman=values['spearman']['value'], rmse=values['rmse'], mae=values['mae'],
            delta_mae=values['delta_mae_macro'], mae_macro=float(macro)))
    return rows


def summarize(rows):
    summary = []
    keys = sorted({(r['task'], r['model'], r['output']) for r in rows})
    for task, model, output in keys:
        selected = [r for r in rows if (r['task'], r['model'], r['output']) == (task, model, output)]
        deterministic = model == 'B0'
        expected = 1 if deterministic else 3
        if len(selected) != expected or (not deterministic and sorted(r['training_seed'] for r in selected) != [42, 43, 44]):
            raise ValueError('Expected one deterministic B0 or three fitted training seeds')
        for field in ['split', 'backbone', 'rows', 'targets']:
            if any(r[field] != selected[0][field] for r in selected):
                raise ValueError('Cannot summarize mixed '+field)
        row = {key: selected[0][key] for key in ['task', 'split', 'backbone', 'model', 'output', 'rows', 'targets']}
        row.update(fitted_seed_count=0 if deterministic else 3, evaluations=len(selected))
        for metric in METRICS:
            values = [r[metric] for r in selected]
            defined = all(v is not None for v in values)
            row[metric+'_defined'] = sum(v is not None for v in values)
            row[metric+'_mean'] = float(np.mean(values)) if defined else None
            row[metric+'_sd'] = float(np.std(values, ddof=1)) if defined and not deterministic else None
        summary.append(row)
    return summary


def write_csv(path, rows):
    if not rows:
        raise ValueError('Cannot export an empty table')
    with Path(path).open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader(); writer.writerows(rows)


def comparison_rows(comparisons):
    rows = []
    for task, result in comparisons.items():
        records = [(r['training_seed'], r['comparison']) for r in result['per_seed']]+[('pooled', result)]
        for seed, comparison in records:
            for output, metrics in comparison['outputs'].items():
                for metric, value in metrics.items():
                    interval = value['ci95'] or [None, None]
                    rows.append(dict(task=task, split='dev', training_seed=seed, output=output, metric=metric,
                        b2=value['a'], b1=value['b'], gain=value['gain'], ci95_low=interval[0], ci95_high=interval[1],
                        valid_replicates=value['valid_replicates'], invalid_replicates=value['invalid_replicates'],
                        conclusion=value['conclusion']))
    return rows


def fmt(row, metric, latex=False):
    mean, deviation = row[metric+'_mean'], row[metric+'_sd']
    if mean is None:
        return 'NA'
    if deviation is None:
        return f'{mean:.4f}'
    return f'${mean:.4f} \\pm {deviation:.4f}$' if latex else f'{mean:.6f} ± {deviation:.6f}'


def scope_details(summary, policy=None):
    """Derive labels from verified rows and reject contradictory table metadata."""
    details = []
    for task in sorted({r['task'] for r in summary}):
        rows = [r for r in summary if r['task'] == task]
        fitted = [r for r in rows if r['model'] in {'B1', 'B2'}]
        counts = {r['rows'] for r in rows}
        targets = {r['targets'] for r in rows}
        families = {r['backbone'] for r in fitted}
        seed_counts = {r['fitted_seed_count'] for r in fitted}
        if ({r['split'] for r in rows} != {'dev'} or len(counts) != 1 or
                len(targets) != 1 or len(families) != 1 or len(seed_counts) != 1):
            raise ValueError('Contradictory development table metadata')
        count, family, seeds = next(iter(counts)), next(iter(families)), next(iter(seed_counts))
        if policy is not None and (count != policy['partitions'][task]['dev'] or
                family != policy['chosen_backbones'][task] or seeds != len(policy['training_seeds'])):
            raise ValueError('Table metadata differs from protocol')
        details.append(dict(task=task, rows=count, backbone=family, seeds=seeds))
    if not details:
        raise ValueError('Cannot render an empty table')
    return details


def backbone_label(family):
    return {'DeBERTaV3': 'DeBERTa-v3'}.get(family, family)


def paper_table(summary):
    details = scope_details(summary)
    scope = '/'.join(f"{r['task'].upper()}{r['rows']}" for r in details)
    models = '; '.join(f"{r['task'].upper()} uses {backbone_label(r['backbone'])}" for r in details)
    seed_counts = {r['seeds'] for r in details}
    if len(seed_counts) != 1:
        raise ValueError('Different fitted seed counts need separate tables')
    seeds = next(iter(seed_counts))
    lines = [r'\begin{table}[htbp]', r'\centering\small', r'\begin{tabular}{llrrrr}', r'\hline',
             r'Output & Model & Spearman & RMSE & MAE & $\Delta$ MAE \\', r'\hline']
    for row in summary:
        cells = [row['task'].upper()+'/'+row['output'], row['model']]+[fmt(row, m, True) for m in METRICS[:4]]
        lines.append(' & '.join(cells)+r' \\')
    lines += [r'\hline', r'\end{tabular}',
        f'\\caption{{Provisional development results on the selected split ({scope}). '
        f'{models}. B1/B2 are mean $\\pm$ sample SD over {seeds} fitted seeds. '
        r'B0 is deterministic: error values are point estimates and Spearman is undefined. '
        r'These are not final-run or internal-test results.}', r'\label{tab:dev}', r'\end{table}']
    return '\n'.join(lines)+'\n'


def report_text(summary, comparisons, policy):
    details = scope_details(summary, policy)
    scope = '; '.join(f"{r['task'].upper()} dev{r['rows']} ({backbone_label(r['backbone'])})" for r in details)
    seeds = '/'.join(str(s) for s in policy['training_seeds'])
    source_count = sum(2*len(c['per_seed']) for c in comparisons.values())
    lines = ['# Tuần 7 — bảng development B0/B1/B2', '',
        f"**Phạm vi:** {scope}; nguồn `{policy.get('dataset', 'selected dataset')}`. "
        'Đây là phân tích dev; bảng không xác nhận final runs hoặc điểm internal test.', '',
        f'B1/B2: mean ± sample SD (`ddof=1`) qua seeds{seeds}. B0 fit duy nhất từ train IDs; '
        'error là point estimate, SD không áp dụng; Spearman undefined ghi NA.', '',
        '| Task/output | Model | Rows / expressions | Spearman | RMSE | MAE | Delta MAE |',
        '|---|---|---|---:|---:|---:|---:|']
    for row in summary:
        cells = [row['task'].upper()+'/'+row['output'], row['model'], f"{row['rows']} / {row['targets']}"]
        lines += ['| '+' | '.join(cells+[fmt(row, metric) for metric in METRICS[:4]])+' |']
    lines += ['', f"CI: paired expression bootstrap{policy['bootstrap']['replicates']:,} draws/RNG{policy['bootstrap']['seed']}; "
        'percentile95, exploratory/unadjusted, conditional trên fitted seeds. Hiệu dương=B2 tốt hơn. '
        'Delta MAE cân đều expression; row MAE và macro-MAE là hai metric riêng.', '', '## B2 so với B1', '']
    for task, comparison in comparisons.items():
        for row in comparison['per_seed']:
            lines += [f"### {task.upper()} seed{row['training_seed']}", '', markdown(row['comparison'])]
        lines += [f'### {task.upper()} pooled{seeds}', '', markdown(comparison)]
    lines += ['## Nguồn và giới hạn', '', f'{source_count} results-only ZIP từ Dataset version1, cùng full manifest, '
        'gold/text/config; checkpoint-history linkage và metric recomputation đạt. B0 không fit dev/test.',
        'Thiết kế đã dùng dev để chọn backbone; CI là exploratory. Không chọn lại seed/recipe bằng test.',
        'Recipe/final-run status được ghi riêng trong readiness.json; không suy đoán final-run completion.', '',
        'Tóm tắt: [Cuong.md](Cuong.md).']
    return '\n'.join(lines)+'\n'


def compare_task(pairs, task, replicates, seed):
    return compare_systems_multiseed(pairs, task, replicates, seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--data-zip', type=Path, required=True)
    parser.add_argument('--protocol', type=Path, default=Path(__file__).with_name('protocol.json'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--report', type=Path, default=ROOT/'reports/week7/results.md')
    parser.add_argument('--paper-table', type=Path, default=Path(__file__).parent/'paper/dev_results.tex')
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    policy_bytes = args.protocol.read_bytes(); policy = json.loads(policy_bytes)
    if policy['evaluation_split'] != 'dev' or policy['internal_test'] != 'closed':
        parser.error('Only development tables are supported; internal test stays closed')
    if args.workers < 1 or args.output.exists():
        parser.error('Use positive workers and a new output directory')
    args.output.mkdir(parents=True)
    (args.output/'PROTOCOL.json').write_bytes(policy_bytes)
    catalog = read_catalog(args.inputs, policy)
    points, b0_provenance, comparisons = [], {}, {}
    for (task, model, seed), run in catalog.items():
        points += point_rows(run['frame'], task, model, policy['chosen_backbones'][task], seed)
    jobs = []
    for task in policy['chosen_backbones']:
        _, _, b0, provenance = train_mean_baseline(catalog[task, 'B2', 42]['path'], args.data_zip)
        points += point_rows(b0, task, 'B0', 'constant', None)
        b0_provenance[task] = provenance
        pairs = [(catalog[task, 'B2', s]['frame'], catalog[task, 'B1', s]['frame']) for s in policy['training_seeds']]
        jobs.append((task, pairs))
    if args.workers == 1:
        for task, pairs in jobs:
            comparisons[task] = compare_task(pairs, task, policy['bootstrap']['replicates'], policy['bootstrap']['seed'])
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {task: pool.submit(compare_task, pairs, task, policy['bootstrap']['replicates'], policy['bootstrap']['seed'])
                       for task, pairs in jobs}
            for task, future in futures.items():
                comparisons[task] = future.result()
                print('Completed dev CI:', task, flush=True)
    for task, comparison in comparisons.items():
        comparison['sources'] = [{name: catalog[task, model, s]['source'] for name, model in [('a', 'B2'), ('b', 'B1')]}
                                 for s in policy['training_seeds']]
        (args.output/f'{task}_B2_vs_B1.json').write_text(json.dumps(comparison, indent=2, allow_nan=False)+'\n')
    summary = summarize(points)
    write_csv(args.output/'per_seed_metrics.csv', points)
    write_csv(args.output/'summary_metrics.csv', summary)
    write_csv(args.output/'comparison_metrics.csv', comparison_rows(comparisons))
    status = dict(version='week7-cuong-dev-analysis-v1', scope=policy['scope'],
        policy_sha256=hashlib.sha256(policy_bytes).hexdigest(), source_count=len(catalog),
        sources=[r['source'] for r in catalog.values()], b0=b0_provenance,
        analysis_environment=dict(python=platform.python_version(), numpy=np.__version__,
                                  pandas=version('pandas'), scipy=version('scipy')),
        fitted_training_seeds=policy['training_seeds'], bootstrap=policy['bootstrap'],
        final_recipe_merged=False, final_runs_verified=0, internal_test_used=False, gpu_training_executed=False)
    (args.output/'STATUS.json').write_text(json.dumps(status, indent=2, allow_nan=False)+'\n')
    args.paper_table.parent.mkdir(parents=True, exist_ok=True)
    args.paper_table.write_text(paper_table(summary))
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(report_text(summary, comparisons, policy))
    print('Dev sources:', len(catalog), '; summary rows:', len(summary), '; CI rows:', len(comparison_rows(comparisons)), flush=True)


if __name__ == '__main__':
    main()
