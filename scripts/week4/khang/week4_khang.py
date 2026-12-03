"""Tuần 4 (Khang): oracle type-level, phân rã phương sai, SD(dự đoán)/SD(gold), Pearson, bias.

Đọc mọi run dev trong results/{nn,pv}/<Model>_seed<N>/. Cần đứng ở nhánh main (có src/compartment).
Chạy: .\\.venv\\Scripts\\python.exe scripts\\week4\\khang\\week4_khang.py
Ghi hai file TSV cạnh script (đè bản cũ).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src'))
from compartment.artifacts import read_bundle
from compartment.data import SCHEMAS
from compartment.metrics import evaluate


def read_run(folder):
    """Dự đoán dev của một run: dev/predictions.tsv, nếu không có thì results ZIP."""
    tsv = folder / 'dev' / 'predictions.tsv'
    if tsv.exists():
        return pd.read_csv(tsv, sep='\t', dtype={'context_id': str})
    zips = sorted(folder.glob('*results*.zip'))
    if len(zips) > 1:
        raise SystemExit(f'{folder}: có nhiều results ZIP, chỉ giữ một: {[z.name for z in zips]}')
    return read_bundle(zips[0])[2] if zips else None


def scores(frame, task, run):
    for output, m in evaluate(frame, task)[0]['outputs'].items():
        pred, gold = frame['pred_' + output], frame['gold_' + output]
        yield dict(task=task, run=run, output=output,
                   spearman=m['spearman']['value'], mae=m['mae'], rmse=m['rmse'],
                   delta_mae=m['delta_mae_macro'], var_corr=m['context_variance']['value'],
                   sd_ratio=pred.std(ddof=0) / gold.std(ddof=0),
                   # co "bình thường" của dự đoán tuyến tính tối ưu RMSE là sd_ratio = pearson
                   pearson=pred.corr(gold), bias=pred.mean() - gold.mean())


def variance_split(frame, output):
    """ANOVA một chiều: tỉ lệ phương sai gold giữa/trong expression, kèm ICC(1)."""
    gold = frame['gold_' + output]
    groups = frame.groupby('target')['gold_' + output]
    mean = groups.transform('mean')
    between = float(((mean - gold.mean()) ** 2).sum())
    within = float(((gold - mean) ** 2).sum())
    n = groups.size().to_numpy()
    k, total = len(n), n.sum()
    msb, msw = between / (k - 1), within / (total - k)
    n0 = (total - (n ** 2).sum() / total) / (k - 1)  # số câu "trung bình" mỗi expression
    return dict(output=output, rows=int(total), expressions=k,
                between=between / (between + within), within=within / (between + within),
                icc1=(msb - msw) / (msb + (n0 - 1) * msw), within_rmse=float(np.sqrt(within / total)))


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
    table, variance = [], []
    for task in ('nn', 'pv'):
        golds = ['gold_' + o for o in SCHEMAS[task]['labels']]
        reference = None
        for folder in sorted((ROOT / 'results' / task).glob('B[0-3]_seed*')):  # bỏ qua comparison_*, thư mục audit
            frame = read_run(folder)
            if frame is None:
                continue
            if set(frame['split']) != {'dev'} or frame[golds].isna().any().any():
                raise SystemExit(f'{folder.name}: cần dự đoán dev có đủ gold')
            gold = frame.set_index('context_id')[golds].sort_index()
            if reference is None:
                reference, reference_gold = frame, gold
            elif not (gold.index.equals(reference_gold.index) and np.allclose(gold, reference_gold)):
                raise SystemExit(f'{folder.name}: ID hoặc gold dev khác run đầu tiên')
            table += scores(frame, task, folder.name)
        if reference is None:
            print(f'{task}: chưa có run nào trong results/{task}/, bỏ qua')
            continue
        oracle = reference.copy()
        for output in SCHEMAS[task]['labels']:
            oracle['pred_' + output] = reference.groupby('target')['gold_' + output].transform('mean')
            variance.append(dict(task=task, **variance_split(reference, output)))
        rows = list(scores(oracle, task, 'ORACLE'))
        for row, split in zip(rows, variance[-len(rows):]):
            # tự kiểm tra: sai số của oracle đúng bằng phần dao động bên trong expression
            assert np.isclose(row['rmse'], split['within_rmse'])
        table += rows
    if not table:
        raise SystemExit('Không tìm thấy run nào. Xem cấu trúc thư mục ở đầu file.')
    out = Path(__file__).resolve().parent
    for name, data in (('week4_scores', table), ('week4_variance', variance)):
        frame = pd.DataFrame(data)
        frame.to_csv(out / f'{name}.tsv', sep='\t', index=False)
        print(f'\n== {name} ==\n{frame.to_string(index=False, float_format="{:.4f}".format, na_rep="NA")}')


if __name__ == '__main__':
    main()
