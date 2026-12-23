"""Close week-5 numeric gates using dev artifacts retrieved from Dataset v1.

Historical NN504/PV231 only; requires the same full manifest as its references.
Keeps previous results and records supplementary evidence separately. No GPU run.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
import hashlib
import json
from pathlib import Path
import sys
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).parent))
from complete_comparisons import verified_bundle, verified_pair, train_mean_baseline, legacy_parity
from fetch_grid_results import check_split_membership
from compare import compare_seed_bundles, markdown
from compartment.metrics import compare_systems, evaluate


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def same_numeric_result(before, after):
    """Allow only float roundoff; identity, counts and conclusion labels stay exact."""
    if isinstance(before, dict) and isinstance(after, dict):
        return before.keys() == after.keys() and all(same_numeric_result(before[k], after[k]) for k in before)
    if isinstance(before, list) and isinstance(after, list):
        return len(before) == len(after) and all(same_numeric_result(a, b) for a, b in zip(before, after))
    if isinstance(before, float) and isinstance(after, float):
        return bool(np.isclose(before, after, rtol=0, atol=1e-12))
    return type(before) is type(after) and before == after


def audit_sources(grid, historical, received):
    evidence = json.loads((grid/'DOWNLOAD.json').read_text())
    expected = {(task, model, family, seed) for task in ['nn', 'pv']
                for model in ['B1', 'B2']
                for family in (['BERT'] if model == 'B1' else ['BERT', 'RoBERTa'])
                for seed in [42, 43, 44]}
    references = {
        'nn': received/'envmatch/NN_B2_seed42_full_results.zip',
        'pv': historical/'week4/PV_B2_seed43_full_results.zip',
    }
    reference = {task: verified_bundle(path) for task, path in references.items()}
    catalog, comparisons, environments = {}, [], set()
    for run in evidence['runs']:
        key = (run['task'], run['model'], run['family'], run['seed'])
        if key not in expected or key in catalog or run['version'] != 1:
            raise ValueError('Unexpected/duplicate Dataset run or version')
        path = (grid/run['local_bundle']).resolve()
        if not path.is_relative_to(grid.resolve()) or sha(path) != run['local_bundle_sha256']:
            raise ValueError('Local Dataset bundle differs from download evidence')
        meta, frame, manifest = verified_bundle(path)
        check_split_membership(meta, manifest)
        task, model, family, training_seed = key
        if (meta['task'], meta['model'], meta['seed']) != (task, model, training_seed):
            raise ValueError('Dataset metadata identity mismatch')
        backbone = {'BERT': 'bert-base-uncased', 'RoBERTa': 'FacebookAI/roberta-base'}[family]
        if meta['config']['backbone'] != backbone:
            raise ValueError('Dataset backbone identity mismatch')
        if manifest != reference[task][2]:
            raise ValueError('Dataset manifest differs from historical split')
        columns = ['target', 'context', 'part1', 'part2']+['gold_'+o for o in meta['output_order']]
        ordered = frame.set_index('context_id').sort_index()
        ref = reference[task][1].set_index('context_id').sort_index()
        if not ordered[columns].equals(ref[columns]):
            raise ValueError('Dataset IDs/gold/text differ from historical dev')
        with zipfile.ZipFile(path) as archive:
            published = json.loads(archive.read('metrics.json'))['outputs']
        actual = evaluate(frame, task)[0]['outputs']
        for output, values in actual.items():
            for metric in ['rmse', 'mae', 'delta_mae_macro']:
                if not np.isclose(values[metric], published[output][metric], rtol=0, atol=1e-12):
                    raise ValueError('Dataset metric recomputation failed: '+metric)
            if not np.isclose(values['spearman']['value'], published[output]['spearman']['value'], rtol=0, atol=1e-12):
                raise ValueError('Dataset Spearman recomputation failed')
        environments.add(json.dumps(dict(packages=meta['packages'], python=meta['python'], device=meta['device']), sort_keys=True))
        old = None
        if family == 'BERT':
            if task == 'nn' and training_seed == 42:
                old = received/f'envmatch/NN_{model}_seed42_full_results.zip'
            elif model == 'B2':
                old = historical/f'week4/{task.upper()}_B2_seed{training_seed}_full_results.zip'
        if old is not None and old.is_file():
            previous = verified_bundle(old)[1].set_index('context_id').sort_index()
            pred = ['pred_'+o for o in meta['output_order']]
            delta = float(np.max(np.abs(previous[pred].to_numpy()-ordered[pred].to_numpy())))
            comparisons.append(dict(tag=run['tag'], maximum_prediction_difference=delta,
                exact_prediction_match=delta == 0, same_original_archive_proven=False))
        catalog[key] = path
    if set(catalog) != expected:
        raise ValueError('Missing Dataset runs')
    return catalog, dict(retrieved_on=evidence['retrieved_on'], runs=evidence['runs'],
        verified_runs=len(catalog), historical_prediction_checks=comparisons,
        environment_count=len(environments), full_manifest_gold_text_match=True,
        dev_metrics_recomputed=True, source_generation='Dataset version1; retrieved16/12, supplementary evidence',
        same_original_archives_or_training_dates_proven=False,
        model_weights_downloaded=False, pretrained_inference_executed=False, test_used=False)


def previous_results(previous, historical, received, replicates):
    available = {}
    for root in [historical, received]:
        for path in root.rglob('*results.zip'):
            available[sha(path)] = path
    results = {}
    for path in sorted(previous.glob('*.json')):
        if path.name in ['STATUS.json', 'legacy_parity.json']:
            continue
        result = json.loads(path.read_text())
        if result['replicates'] != replicates or result['seed'] != 42:
            raise ValueError('Previous bootstrap settings differ')
        pairs = result['sources'] if isinstance(result['sources'], list) else [result['sources']]
        for pair in pairs:
            for source in pair.values():
                if 'filename' in source and source['sha256'] not in available:
                    raise ValueError('Previous source bytes are unavailable or changed')
            if pair['b'].get('method') == 'manifest train-label mean':
                _, _, _, actual = train_mean_baseline(available[pair['a']['sha256']], received/'cosense-data.zip')
                if not same_numeric_result(actual, pair['b']):
                    raise ValueError('Previous B0 provenance differs')
        results[path.stem] = result
    if not results:
        raise ValueError('First run complete_comparisons.py to build previous results')
    return results


def calculate_group(task, kind, paths, replicates):
    for pair in paths:
        verified_pair(*pair)
    pooled = compare_seed_bundles(paths, replicates, 42)
    stem = f'{task}_{kind}'
    results = {stem+'_fixed_seeds42_43_44': pooled}
    for item, source in zip(pooled['per_seed'], pooled['sources'], strict=True):
        result = copy.deepcopy(item['comparison'])
        result['sources'] = source
        result['evidence_generation'] = 'Dataset version1 retrieved16/12; supplementary'
        results[f"{stem}_seed{item['training_seed']}"] = result
    return results


def calculate_b0(task, training_seed, path, data_zip, replicates):
    meta, frame, baseline, provenance = train_mean_baseline(path, data_zip)
    if (meta['task'], meta['seed']) != (task, training_seed):
        raise ValueError('B0 source identity mismatch')
    result = compare_systems(frame, baseline, task, replicates, 42)
    result['sources'] = dict(a=dict(filename=path.name, sha256=sha(path), model='B2',
        training_seed=training_seed, config=meta['config']), b=provenance)
    return {f'{task}_b2_vs_b0_seed{training_seed}': result}


def write_result(directory, name, result):
    (directory/(name+'.json')).write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')


def validate_numeric_gates(results, parity):
    if parity.get('status') != 'passed':
        raise ValueError('Real PV42 parity has not passed')
    required = {'nn_b3_vs_b2_seed42', 'nn_b2_vs_b1_seed42_envmatch',
                'nn_selector_r_vs_s_seed43', 'nn_selector_r_vs_s_seed44'}
    for task in ['nn', 'pv']:
        for kind in ['b2_vs_b1', 'b2_vs_b0', 'roberta_vs_bert']:
            required.update(f'{task}_{kind}_seed{s}' for s in [42, 43, 44])
        required.update(f'{task}_{kind}_fixed_seeds42_43_44'
                        for kind in ['b2_vs_b1', 'roberta_vs_bert'])
    missing = required-set(results)
    if missing:
        raise ValueError('Incomplete numeric matrix: '+', '.join(sorted(missing)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--grid', type=Path, default=ROOT/'results/week5_cuong_grid')
    parser.add_argument('--received', type=Path, default=ROOT/'results/week5_cuong_received')
    parser.add_argument('--previous', type=Path, default=ROOT/'results/week5_cuong_completion')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--report', type=Path, default=ROOT/'reports/week5/comparisons.md')
    parser.add_argument('--replicates', type=int, default=10000)
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    if args.workers < 1 or args.replicates < 1:
        parser.error('workers and replicates must be positive')
    catalog, evidence = audit_sources(args.grid, args.input, args.received)
    results = previous_results(args.previous, args.input, args.received, args.replicates)
    prior_names = set(results)
    args.output.mkdir(parents=True, exist_ok=False)
    write_result(args.output, 'SOURCE_VERIFICATION', evidence)
    for name, result in results.items():
        write_result(args.output, name, result)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {}
        for task in ['nn', 'pv']:
            for kind in ['b2_vs_b1', 'roberta_vs_bert']:
                paths = [(catalog[task, 'B2', 'BERT', s], catalog[task, 'B1', 'BERT', s])
                         if kind == 'b2_vs_b1' else
                         (catalog[task, 'B2', 'RoBERTa', s], catalog[task, 'B2', 'BERT', s])
                         for s in [42, 43, 44]]
                future = pool.submit(calculate_group, task, kind, paths, args.replicates)
                futures[future] = task+'_'+kind
        for s in [42, 44]:
            future = pool.submit(calculate_b0, 'pv', s, catalog['pv', 'B2', 'BERT', s],
                                 args.received/'cosense-data.zip', args.replicates)
            futures[future] = f'pv_b2_vs_b0_seed{s}'
        parity_job = pool.submit(legacy_parity, catalog['pv', 'B2', 'BERT', 42],
                                 catalog['pv', 'B1', 'BERT', 42], args.replicates, 42)
        futures[parity_job] = 'legacy_parity'
        for future in as_completed(futures):
            label = futures[future]
            addition = future.result()
            if label == 'legacy_parity':
                write_result(args.output, label, addition)
            else:
                for name, result in addition.items():
                    if name in prior_names:
                        # Preserve prior source provenance if numerics are unchanged.
                        before = results[name]['outputs']
                        if not same_numeric_result(before, result['outputs']):
                            raise ValueError('New evidence changes an existing result: '+name)
                        continue
                    results[name] = result
                    write_result(args.output, name, result)
            print('Completed:', label, flush=True)
    parity = json.loads((args.output/'legacy_parity.json').read_text())
    validate_numeric_gates(results, parity)
    status = dict(numeric_comparison_matrix='complete', legacy_parity_pv42='passed_mae_macro',
        training_dates_or_original_archive_identity='unproven; Dataset v1 is supplementary evidence',
        pr_created=False, peer_review_complete=False, merged_into_main=False)
    write_result(args.output, 'STATUS', status)
    lines = ['# So sánh tuần5 — hoàn thiện số liệu ngày16/12/2026', '',
        f'Paired expression bootstrap: {args.replicates} draws, RNG42. Hiệu dương=A tốt hơn.',
        'CI exploratory, chưa hiệu chỉnh multiple comparisons; pooled CI conditional on fixed fitted seeds, không đo training tương lai.',
        'Nguồn bổ sung: bốn Kaggle Dataset version1, được phát hiện qua handoff tuần7 trên nhánh mdat/week6. Không chạy lại GPU hoặc sửa notebook.',
        'Full manifest, ID/gold/context, metrics và non-seed config đã kiểm; tất cả dùng split lịch sử504 NN/231 PV, không trộn505/236.',
        'Chưa chứng minh các Dataset chứa đúng archive gốc của tuần3; ghi đây là bằng chứng bổ sung16/12, không xác nhận hồi tố thời điểm hoàn thành.',
        'NN42 pilot/envmatch giữ nguồn cũ; CI pooled B2–B1 sử dụng bộ Dataset nhất quán cả ba seed. Không coi các bản nguồn lặp là training seeds độc lập.', '']
    for heading, names in [('Kết quả đã có — giữ số liệu và provenance', sorted(prior_names)),
                           ('Bổ sung từ Dataset v1', sorted(set(results)-prior_names))]:
        lines += ['## '+heading, '']
        for name in names:
            lines += ['### '+name, '', markdown(results[name])]
    parity = json.loads((args.output/'legacy_parity.json').read_text())
    lines += ['## Parity PV42 thật', '',
        f"`mae_macro` gain={parity['new']['gain']:.12f}; CI95={parity['new']['ci95']}. Khớp comparator cũ trong1e-12, cùng{args.replicates:,} draws/RNG42.",
        'Comparator cũ cân đều expression. Row MAE là metric khác, không ép hai CI thành một.', '',
        '## Trạng thái bàn giao', '',
        'Đủ số liệu B2–B1 NN/PV từng seed và pooled, B2–B0 các seed, selector NN43/44, B3 NN42, RoBERTa–BERT NN/PV từng seed và pooled.',
        'Chưa PR, peer review của Đạt hoặc merge công cụ vào main. Không thay recipe sau phân tích exploratory.',
        'Nguồn và nhận xét: [report Cương](Cuong.md).']
    args.report.write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    main()
