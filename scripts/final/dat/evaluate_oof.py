"""So hệ dat-final với hệ đang khóa trên cùng 5 fold, từng bậc thay đổi, CI95 bootstrap theo expression.

    python -X utf8 scripts/final/dat/evaluate_oof.py --old <thư mục> --new <thư mục> --out scripts/final/dat

--old: `{nn,pv}_{DeBERTaV3,BERT}_seed*_oof.tsv` của hệ khóa. --new: `oof_<thành viên>_seed*_fold*.tsv` của hệ mới.
Thành viên và trọng số lấy từ `use` trong final_system.json.
Tiếng Anh: bỏ mọi expression thuộc internal test (split 504/231) khỏi điểm, vì nhóm chỉ chọn hệ trên phần ngoài internal test.
Tiếng Đức chưa có split nội bộ và chưa có hệ khóa: dùng toàn bộ train, mốc so là thành viên đầu tiên trong `use`.
--internal: ngược lại, chỉ chấm các expression internal test (vẫn là dự đoán ngoài fold). Chỉ chạy một lần sau khi đã chốt hệ,
để kiểm lại trên phần chưa dùng khi chọn; không quay lại sửa hệ theo số này.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUTPUTS = {'nn': ['ModAvg', 'HeadAvg'], 'pv': ['Avg']}
LOCKED = {'en-nn': 'DeBERTaV3', 'en-pv': 'BERT'}  # plan/recipe_final.md
FINAL = 'dat-final'


def ranks(x):
    _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(counts)-(counts-1)/2)[inverse]


def spearman(a, b):
    a, b = ranks(a), ranks(b)
    return float(np.corrcoef(a, b)[0, 1])


def rmse(a, b):
    return float(np.sqrt(np.mean((a-b)**2)))


def read_old(folder, ds, output, backbone=None):
    """{seed: Series dự đoán} của thiết kế cũ, kèm bảng gold/target/fold. Mặc định lấy backbone đang khóa."""
    runs, frame = {}, None
    for path in sorted(Path(folder).rglob(f'{ds[3:]}_{backbone or LOCKED[ds]}_seed*_oof.tsv')):
        d = pd.read_csv(path, sep='\t', dtype={'context_id': str}).set_index('context_id')
        seed = path.name.split('_seed')[1].split('_')[0]
        runs[seed] = d['pred_'+output]
        if frame is None: frame = d[['target', 'fold']].assign(gold=d['gold_'+output], found=d['fallback_reason'].isna())
    return runs, frame


def read_new(folder, ds, output):
    """{config: {seed: Series}}: lấy epoch cuối; seed chưa đủ 5 fold thì bỏ và báo."""
    parts, frame, runs = {}, None, {}
    for path in sorted(Path(folder).rglob('oof_*_seed*_fold*.tsv')):
        config, rest = path.name[4:].rsplit('_seed', 1)
        d = pd.read_csv(path, sep='\t', dtype={'context_id': str})
        d = d[(d.ds == ds) & (d.output == output)]
        if len(d): parts.setdefault((config, rest.split('_fold')[0]), []).append(d)
    for (config, seed), frames in parts.items():
        d = pd.concat(frames).set_index('context_id')
        if d.fold.nunique() < 5: print(f'  bỏ {config} seed {seed} {ds}: mới có {d.fold.nunique()} fold'); continue
        assert d.index.is_unique
        last = max((c for c in d if c.startswith('pred_e')), key=lambda c: int(c[6:]))
        runs.setdefault(config, {})[seed] = d[last]
        frame = d[['target', 'fold', 'gold']] if frame is None else frame
    return runs, frame


def outside_internal_test(ds, frame, internal=False):
    if not ds.startswith('en'): return frame
    part = json.loads((ROOT / f'data/splits/{ds[3:]}/split_manifest.json').read_text(encoding='utf-8'))['target_partition']
    return frame[frame.target.map(part).eq('test') == internal]


def group_mean(x, group):
    return (np.bincount(group, x)/np.bincount(group))[group]


def compare(y, systems, reference, group, draws, seed=42):
    """Điểm và CI95 của chênh so với `reference`, bốc lại theo expression."""
    rng, rows, n = np.random.default_rng(seed), [], group.max()+1
    members = [np.flatnonzero(group == g) for g in range(n)]
    diff = {k: [] for k in systems}
    for _ in range(draws):
        i = np.concatenate([members[g] for g in rng.integers(0, n, n)])
        base = spearman(y[i], systems[reference][i]), rmse(y[i], systems[reference][i])
        for k, p in systems.items():
            if k != reference: diff[k].append((spearman(y[i], p[i])-base[0], base[1]-rmse(y[i], p[i])))
    sd = lambda x: np.sqrt(np.bincount(group, (x-group_mean(x, group))**2)/np.bincount(group))
    for k, p in systems.items():
        row = dict(system=k, spearman=spearman(y, p), rmse=rmse(y, p), context_variance=spearman(sd(y), sd(p)))
        if k != reference:
            low, high = np.percentile(np.array(diff[k]), [2.5, 97.5], axis=0)
            row.update(gain_spearman=row['spearman']-spearman(y, systems[reference]), spearman_low=low[0], spearman_high=high[0],
                       gain_rmse=rmse(y, systems[reference])-row['rmse'], rmse_low=low[1], rmse_high=high[1])
        rows.append(row)
    return rows


def ladder(ds, output, old, new, members, internal=False):
    """Hệ khóa, từng thành viên, rồi hệ dat-final."""
    base_runs, frame = read_old(old, ds, output) if ds in LOCKED else ({}, None)
    runs, new_frame = read_new(new, ds, output)
    frame = outside_internal_test(ds, new_frame if frame is None else frame, internal)
    index = frame.index
    y, group = new_frame.loc[index, 'gold'].to_numpy(float), pd.factorize(frame.target)[0]
    assert np.allclose(y, frame.gold), 'gold lệch giữa hai nguồn'
    mean = lambda series: np.mean([s.loc[index].to_numpy(float) for s in series], 0)
    systems = {}
    if base_runs: systems[f'Hệ khóa: {LOCKED[ds]} B2, trung bình {len(base_runs)} seed'] = mean(base_runs.values())
    configs = {c: mean(runs[c].values()) for c in members}
    for c, p in configs.items(): systems[c if c == 'llm' else f'{c}, {len(runs[c])} seed'] = p
    systems[FINAL] = np.average(list(configs.values()), axis=0, weights=list(members.values()))
    return y, group, systems


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--old', required=True); parser.add_argument('--new', required=True); parser.add_argument('--out')
    parser.add_argument('--draws', type=int, default=2000); parser.add_argument('--only', nargs='*'); parser.add_argument('--internal', action='store_true')
    args = parser.parse_args()
    use = json.loads((HERE / 'final_system.json').read_text(encoding='utf-8'))['use']
    for ds, members in use.items():
        if args.only and ds not in args.only or args.internal and not ds.startswith('en'): continue
        table = []
        for output in OUTPUTS[ds[3:]]:
            y, group, systems = ladder(ds, output, args.old, args.new, members, args.internal)
            reference = next(iter(systems))
            rows = compare(y, systems, reference, group, args.draws)
            table += [dict(dataset=ds, output=output, sentences=len(y), expressions=int(group.max()+1), **r) for r in rows]
            print(f'\n== {ds} {output}: {len(y)} câu, {group.max()+1} cụm; so với "{reference}"')
            print(pd.DataFrame(rows).round(4).to_string(index=False))
        if args.out: pd.DataFrame(table).round(6).to_csv(Path(args.out)/f'results_{ds}{"_internal" if args.internal else ""}.csv', index=False, lineterminator='\n')


if __name__ == '__main__':
    main()
