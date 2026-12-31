"""Vì sao dat-final hơn hệ đang khóa: điểm sau từng thay đổi, điểm theo cụm và theo câu; và ảnh hưởng của câu với LLM.

    python -X utf8 scripts/final/dat/explain_oof.py --old <thư mục> --new <thư mục> --out scripts/final/dat

Dùng cùng file và cùng cách bỏ internal test như evaluate_oof.py.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_oof import HERE, LOCKED, OUTPUTS, group_mean, outside_internal_test, read_new, read_old, spearman


def average(runs, index):
    return np.mean([s.loc[index].to_numpy(float) for s in runs.values()], 0)


def difference(y, a, b, group, draws=1000, seed=42):
    """Chênh Spearman a - b và CI95, bốc lại theo expression."""
    rng, n = np.random.default_rng(seed), group.max()+1
    members = [np.flatnonzero(group == g) for g in range(n)]; d = []
    for _ in range(draws):
        i = np.concatenate([members[g] for g in rng.integers(0, n, n)])
        d.append(spearman(y[i], a[i])-spearman(y[i], b[i]))
    low, high = np.percentile(d, [2.5, 97.5])
    return dict(before=spearman(y, b), after=spearman(y, a), gain=spearman(y, a)-spearman(y, b), low=low, high=high, n=len(y))


def between(y, p, group):
    """Spearman giữa trung bình dự đoán và trung bình nhãn của từng cụm: có biết cụm nào mờ nghĩa không."""
    mean = lambda x: np.bincount(group, x)/np.bincount(group)
    return spearman(mean(y), mean(p))


def within(y, p, group):
    """Pearson của phần chênh so với trung bình cụm: có theo được từng câu không."""
    return float(np.corrcoef(y-group_mean(y, group), p-group_mean(p, group))[0, 1])


def steps(ds, output, folder, new, members, index, blend, final):
    """Đi từ hệ khóa tới dat-final, mỗi lần đổi một thứ: [(tên bước, trước, sau)]. Tiếng Đức chỉ có bước cuối."""
    path, pairs = [], blend([m for m in members if m != 'llm'])
    if ds in LOCKED:
        base, _ = read_old(folder, ds, output, 'DeBERTaV3'); seeds = sorted(set(base) & set(new['debB_en'])); pick = lambda runs: average({s: runs[s] for s in seeds}, index)
        if LOCKED[ds] != 'DeBERTaV3': path.append(('bước 1: đổi BERT sang DeBERTa-v3-base, thiết kế cũ', average(read_old(folder, ds, output)[0], index), pick(base)))
        path += [(f'bước 2: thiết kế mới, vẫn DeBERTa-v3-base, seed {"/".join(seeds)}', pick(base), pick(new['debB_en'])), ('bước 3: thêm model cặp lớn', pick(new['debB_en']), pairs)]
    return path+[('bước 4: thêm LLM', pairs, final)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--old', required=True); parser.add_argument('--new', required=True); parser.add_argument('--out')
    parser.add_argument('--draws', type=int, default=1000); parser.add_argument('--only', nargs='*')
    args = parser.parse_args(); use = json.loads((HERE / 'final_system.json').read_text(encoding='utf-8'))['use']; rows = []
    for ds, members in use.items():
        if args.only and ds not in args.only: continue
        for output in OUTPUTS[ds[3:]]:
            new, frame = read_new(args.new, ds, output); add = lambda what, **k: rows.append(dict(dataset=ds, output=output, what=what, **k))
            old = {}
            if ds in LOCKED: old, frame = read_old(args.old, ds, output)
            frame = outside_internal_test(ds, frame); index = frame.index; y = frame.gold.to_numpy(float); group = pd.factorize(frame.target)[0]
            blend = lambda names: np.average([average(new[m], index) for m in names], axis=0, weights=[members[m] for m in names])
            final = blend(members)
            if old:
                locked = average(old, index)
                add('giữa các cụm', before=between(y, locked, group), after=between(y, final, group), n=group.max()+1)
                add('trong cụm', before=within(y, locked, group), after=within(y, final, group), n=len(y))
                for k in sorted(frame.fold.unique()): i = (frame.fold == k).to_numpy(); add(f'fold {k}', before=spearman(y[i], locked[i]), after=spearman(y[i], final[i]), n=int(i.sum()))
                for name, i in (('hệ khóa tìm được cụm trong câu', frame.found.to_numpy(bool)), ('hệ khóa không tìm được cụm', ~frame.found.to_numpy(bool))):
                    if i.sum() >= 50: add(name, before=spearman(y[i], locked[i]), after=spearman(y[i], final[i]), n=int(i.sum()))
            for name, before, after in steps(ds, output, args.old, new, members, index, blend, final): add(name, **difference(y, after, before, group, args.draws))
            kind = lambda name: average(new[name], index)
            add('LLM: thêm câu vào câu hỏi chỉ có cụm từ', **difference(y, kind('llm'), kind('llm-type'), group, args.draws))
            add('LLM: chỉ câu hỏi có câu so với chỉ có cụm từ', **difference(y, kind('llm-ctx'), kind('llm-type'), group, args.draws))
    table = pd.DataFrame(rows)
    print(table.round(3).to_string(index=False, na_rep=''))
    if args.out: table.round(6).to_csv(Path(args.out)/'explain.csv', index=False, lineterminator='\n')


if __name__ == '__main__':
    main()
