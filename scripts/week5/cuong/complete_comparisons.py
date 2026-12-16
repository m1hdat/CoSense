"""Complete available week-5 comparisons; never infer missing predictions.

Use --pairs with a JSON object mapping comparison names to [A_ZIP, B_ZIP]
to add artifacts supplied later. Paths in that object are relative to --input.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/'scripts'))
from compare import _read_system_bundle, compare_bundles, compare_seed_bundles, markdown
from compartment.data import SCHEMAS
from compartment.metrics import compare_predictions, compare_systems
import numpy as np


def verified_bundle(path):
    meta, _, frame = _read_system_bundle(path)
    with zipfile.ZipFile(path) as archive:
        if archive.testzip() is not None:
            raise ValueError('Results ZIP CRC failure')
        manifest = json.loads(archive.read('split_manifest.json'))
    partitions = manifest['partitions']
    all_ids = [str(cid) for ids in partitions.values() for cid in ids]
    if len(all_ids) != len(set(all_ids)):
        raise ValueError('Manifest partitions overlap or contain duplicates')
    if (set(frame['split']) != {'dev'} or
            set(frame.context_id.astype(str)) != set(map(str, partitions['dev']))):
        raise ValueError('Expected complete frozen dev predictions')
    if manifest['task'] != meta['task'] or meta.get('config', {}).get('smoke'):
        raise ValueError('Expected full run with matching task')
    return meta, frame, manifest


def verified_pair(a_path, b_path):
    a, b = verified_bundle(a_path), verified_bundle(b_path)
    if a[2] != b[2]:
        raise ValueError('Cannot compare different frozen manifests')
    if a[0]['task'] != b[0]['task'] or a[0]['seed'] != b[0]['seed']:
        raise ValueError('Expected same task and training seed')
    return a, b


def train_mean_baseline(source_path, data_zip):
    """Read labels only for manifest train IDs; never fit B0 on dev/test."""
    meta, frame, manifest = verified_bundle(source_path)
    if meta['model'] != 'B2':
        raise ValueError('Expected B2 source for train-mean comparison')
    task = meta['task']; labels = SCHEMAS[task]['labels']
    with zipfile.ZipFile(data_zip) as archive:
        members = [n for n in archive.namelist() if Path(n).name == f'en-{task}-train.tsv']
        if len(members) != 1 or archive.getinfo(members[0]).file_size > 20_000_000:
            raise ValueError('Expected one bounded raw training TSV in dataset ZIP')
        raw = archive.read(members[0])
    source_hash = hashlib.sha256(raw).hexdigest()
    if source_hash != manifest['source_sha256']:
        raise ValueError('Raw data does not match run manifest source')
    train_ids = set(map(str, manifest['partitions']['train']))
    seen = set(); values = {label: [] for label in labels}
    for row in csv.DictReader(io.StringIO(raw.decode('utf-8-sig')), delimiter='\t'):
        cid = row['ContextID']
        if cid not in train_ids:
            continue
        if cid in seen:
            raise ValueError('Duplicate train ID')
        seen.add(cid)
        for label in labels:
            value = float(row[label])
            if not np.isfinite(value) or not 0 <= value <= 5:
                raise ValueError('Invalid train label')
            values[label].append(value)
    if seen != train_ids or not seen:
        raise ValueError('Missing manifest train IDs')
    means = {label: float(np.mean(values[label])) for label in labels}
    columns = ['context_id', 'task', 'target', 'split', 'seed']
    columns += [c for c in ['context', 'part1', 'part2'] if c in frame]
    columns += ['gold_'+label for label in labels]
    baseline = frame[columns].copy(); baseline['model'] = 'B0'
    for label, mean in means.items():
        baseline['pred_'+label] = mean
    return meta, frame, baseline, dict(model='B0', method='manifest train-label mean',
        train_rows=len(seen), train_means=means, source_sha256=source_hash,
        dataset_filename=Path(data_zip).name, fitted_on_dev_or_test=False)


def legacy_parity(b2_path, b1_path, replicates, seed):
    (ma, a, _), (mb, b, _) = verified_pair(b2_path, b1_path)
    if (ma['task'], ma['model'], mb['model'], ma['seed']) != ('pv', 'B2', 'B1', 42):
        raise ValueError('Parity gate requires real PV B2/B1 seed42')
    new = compare_systems(a, b, 'pv', replicates, seed)['outputs']['Avg']
    old, _ = compare_predictions(b, a, 'pv', replicates, seed)
    old = old['Avg']; macro = new['mae_macro']
    matches = (np.allclose(macro['ci95'], old['ci95'], atol=1e-12, rtol=0) and
               np.isclose(macro['gain'], old['macro_mae_gain'], atol=1e-12, rtol=0))
    if not matches:
        raise ValueError('Legacy macro MAE parity failed')
    return dict(status='passed', compared_metric='mae_macro', replicates=replicates,
        seed=seed, new=macro, legacy=old,
        note='Row MAE and expression-macro MAE are different estimands.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--received', type=Path, default=ROOT/'results/week5_cuong_received')
    parser.add_argument('--previous', type=Path, default=ROOT/'results/week5_cuong_10k')
    parser.add_argument('--pairs', type=Path, help='Additional verified pairs, keyed by comparison name')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--report', type=Path, default=ROOT/'reports/week5/comparisons.md')
    parser.add_argument('--replicates', type=int, default=10000)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    results = {}; status = {}
    # Existing results are reused only after checking exact source bytes and protocol settings.
    for path in sorted(args.previous.glob('*.json')):
        result = json.loads(path.read_text())
        if result['replicates'] != args.replicates or result['seed'] != 42:
            raise ValueError('Previous results use different bootstrap settings')
        for pair in result['sources'] if isinstance(result['sources'], list) else [result['sources']]:
            for side, source in pair.items():
                folder = ('week4' if 'seed43' in source['filename'] or 'seed44' in source['filename']
                          else 'Bx_bias' if 'bias' in path.name and side == 'a' else 'Bx')
                source_path = args.input/folder/source['filename']
                if hashlib.sha256(source_path.read_bytes()).hexdigest() != source['sha256']:
                    raise ValueError('Previous source bytes changed')
        results[path.stem] = result
    initial = [
        ('nn_b2_vs_b1_seed42', 'Bx/NN_B2_seed42_full_results.zip', 'Bx/NN_B1_seed42_full_results.zip'),
        ('nn_bias_vs_baseline_b2_seed42', 'Bx_bias/NN_B2_seed42_full_results.zip', 'Bx/NN_B2_seed42_full_results.zip'),
        ('nn_selector_r_vs_s_seed43', 'week4/NN_B2_seed43_full_RMSE_results.zip', 'week4/NN_B2_seed43_full_results.zip'),
        ('nn_selector_r_vs_s_seed44', 'week4/NN_B2_seed44_full_RMSE_results.zip', 'week4/NN_B2_seed44_full_results.zip'),
        ('pv_selector_r_vs_s_seed43', 'week4/PV_B2_seed43_full_RMSE_results.zip', 'week4/PV_B2_seed43_full_results.zip'),
    ]
    for name, a, b in initial:
        paths = [args.input/a, args.input/b]
        if name not in results and all(p.is_file() for p in paths):
            verified_pair(*paths)
            results[name] = compare_bundles(*paths, args.replicates, 42)
            print('Completed:', name, flush=True)
    selector_pairs = [(args.input/f'week4/NN_B2_seed{s}_full_RMSE_results.zip',
                       args.input/f'week4/NN_B2_seed{s}_full_results.zip') for s in [43, 44]]
    pooled_name = 'nn_selector_r_vs_s_fixed_seeds43_44'
    if pooled_name not in results and all(p.is_file() for pair in selector_pairs for p in pair):
        for pair in selector_pairs:
            verified_pair(*pair)
        results[pooled_name] = compare_seed_bundles(selector_pairs, args.replicates, 42)
        print('Completed:', pooled_name, flush=True)
    pairs = {
        'nn_b2_vs_b1_seed42_envmatch': [args.received/'envmatch'/f'NN_B{m}_seed42_full_results.zip' for m in [2, 1]],
        'nn_b3_vs_b2_seed42': [args.received/'b3_nn/NN_B3_seed42_full_results.zip',
                             args.received/'envmatch/NN_B2_seed42_full_results.zip'],
    }
    if args.pairs:
        pairs.update({name: [args.input/p for p in paths]
                      for name, paths in json.loads(args.pairs.read_text()).items()})
    for name, paths in pairs.items():
        if not all(path.is_file() for path in paths):
            status[name] = 'missing results ZIP'; continue
        verified_pair(*paths)
        results[name] = compare_bundles(*paths, args.replicates, 42)
        print('Completed:', name, flush=True)
        status[name] = 'completed'
    candidates = [('nn', 42, args.received/'envmatch/NN_B2_seed42_full_results.zip')]
    candidates += [('nn', seed, args.input/f'week4/NN_B2_seed{seed}_full_results.zip') for seed in [43, 44]]
    candidates += [('pv', 43, args.input/'week4/PV_B2_seed43_full_results.zip')]
    data_zip = args.received/'cosense-data.zip'
    for task, training_seed, source in candidates:
        name = f'{task}_b2_vs_b0_seed{training_seed}'
        if not source.is_file() or not data_zip.is_file():
            status[name] = 'missing B2 results or matching raw train data'; continue
        meta, frame, baseline, provenance = train_mean_baseline(source, data_zip)
        if (meta['task'], meta['seed']) != (task, training_seed):
            raise ValueError('B0 comparison source identity mismatch')
        result = compare_systems(frame, baseline, task, args.replicates, 42)
        result['sources'] = dict(a=dict(filename=source.name, model='B2', training_seed=training_seed,
            config=meta['config'], sha256=hashlib.sha256(source.read_bytes()).hexdigest()), b=provenance)
        results[name] = result; status[name] = 'completed'
        print('Completed:', name, flush=True)
    for task in ['nn', 'pv']:
        for training_seed in [42, 43, 44]:
            name = f'{task}_b2_vs_b1_seed{training_seed}'
            if name == 'nn_b2_vs_b1_seed42':
                status[name] = status.get(name+'_envmatch', 'missing envmatch results ZIP')
            else:
                status[name] = 'completed' if name in results else 'missing results ZIP'
    status['roberta_vs_bert'] = 'missing accessible results with same frozen manifest'
    parity_name = 'pv_b2_vs_b1_seed42'
    if parity_name in pairs and status.get(parity_name) == 'completed':
        parity = legacy_parity(*pairs[parity_name], args.replicates, 42)
    else:
        parity = dict(status='blocked', reason='Missing real PV B1/B2 seed42 results ZIP')
    (args.output/'legacy_parity.json').write_text(json.dumps(parity, indent=2, allow_nan=False)+'\n')
    status['legacy_parity_pv42'] = parity['status']
    for name, result in results.items():
        (args.output/f'{name}.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    (args.output/'STATUS.json').write_text(json.dumps(status, indent=2)+'\n')
    lines = ['# So sánh tuần 5 — cập nhật 16/12/2026', '',
        f'Paired expression bootstrap, {args.replicates} draws, RNG42; hiệu dương = A tốt hơn.',
        'CI exploratory từng output/metric, chưa hiệu chỉnh multiple comparisons. CI gộp chỉ có điều kiện trên fitted models.',
        'B0 chỉ fit nhãn train đúng manifest. Spearman của B0 hằng không xác định; không thay bằng0.',
        'NN42 pilot và envmatch báo riêng; các split khác nhau không gộp.', '']
    for name, result in results.items():
        lines += [f'## {name}', '', markdown(result)]
    lines += ['## Đối chiếu checklist tuần5', '', '| So sánh / kiểm chứng | Trạng thái |', '|---|---|']
    lines += [f'| {name} | {value} |' for name, value in status.items()]
    lines += ['', '## Ảnh hưởng tới kết luận cũ', '',
        'Giữ nguyên recipe và số liệu tuần3/4. CI bổ sung bằng chứng riêng từng output/metric; chưa đủ cặp PV/ba seed để thay kết luận toàn hệ thống.',
        'Parity comparator cũ phải đối chiếu `mae_macro`; row MAE là chỉ số khác. Chưa có PV42 thật thì gate vẫn blocked.',
        'PR/review của Đạt và merge vào main chưa hoàn tất. Chi tiết nguồn, kết quả và giới hạn: [report Cương](Cuong.md).']
    args.report.write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    main()
