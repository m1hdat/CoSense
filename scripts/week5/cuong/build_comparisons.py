"""Recompute available local comparisons; explicitly list missing requested evidence."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/'scripts'))
from compare import compare_bundles, compare_seed_bundles, markdown


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True, help='Folder containing Bx, Bx_bias and week4 artifacts')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--report', type=Path, default=ROOT/'reports/week5/comparisons.md')
    parser.add_argument('--replicates', type=int, default=10000)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    specifications = [
        ('nn_b2_vs_b1_seed42','Bx/NN_B2_seed42_full_results.zip','Bx/NN_B1_seed42_full_results.zip'),
        ('nn_bias_vs_baseline_b2_seed42','Bx_bias/NN_B2_seed42_full_results.zip','Bx/NN_B2_seed42_full_results.zip'),
        ('nn_selector_r_vs_s_seed43','week4/NN_B2_seed43_full_RMSE_results.zip','week4/NN_B2_seed43_full_results.zip'),
        ('nn_selector_r_vs_s_seed44','week4/NN_B2_seed44_full_RMSE_results.zip','week4/NN_B2_seed44_full_results.zip'),
        ('pv_selector_r_vs_s_seed43','week4/PV_B2_seed43_full_RMSE_results.zip','week4/PV_B2_seed43_full_results.zip'),
    ]
    lines = ['# So sánh tuần 5 — protocol exploratory đã chọn', '',
        f'Bootstrap ghép cặp theo expression, {args.replicates} lần, RNG seed42. Hiệu dương = A tốt hơn.',
        'CI percentile 95% theo expression; nhãn áp dụng riêng metric/output, không tự quyết định recipe. CI gộp bên dưới có điều kiện trên các model đã train, không đo nhiễu training tương lai.', '',
        '## Các cặp có artifacts', '']
    for label, a, b in specifications:
        lines += [f'### {label}', '', f'A = `{a}`; B = `{b}`.', '']
        if not (args.input/a).is_file() or not (args.input/b).is_file():
            lines += ['Chưa có đủ hai ZIP; chưa chấm.', '']; continue
        result = compare_bundles(args.input/a,args.input/b,args.replicates,42)
        (args.output/f'{label}.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        lines += [markdown(result)]
        print('Completed:', label, flush=True)
    selector_pairs=[(args.input/f'week4/NN_B2_seed{s}_full_RMSE_results.zip',args.input/f'week4/NN_B2_seed{s}_full_results.zip') for s in [43,44]]
    lines += ['## Selector NN — CI gộp fixed fitted seeds43/44', '']
    if all(path.is_file() for pair in selector_pairs for path in pair):
        pooled=compare_seed_bundles(selector_pairs,args.replicates,42)
        (args.output/'nn_selector_r_vs_s_fixed_seeds43_44.json').write_text(json.dumps(pooled,indent=2,allow_nan=False)+'\n')
        lines += [markdown(pooled)]
        print('Completed: nn_selector_r_vs_s_fixed_seeds43_44',flush=True)
    else:
        lines += ['Thiếu ZIP của một seed; không gộp.', '']
    lines += ['## Chưa thể chấm từ artifacts hiện có', '',
        '| Cặp được giao | Trạng thái |', '|---|---|',
        '| B2–B1 NN43/44 | Thiếu results ZIP B1 đúng run; bảng tổng hợp không đủ bootstrap |',
        '| B2–B1 PV42/43/44 | Thiếu B1/B2 ZIP tương ứng; PV43 hiện chỉ có B2 hai selector |',
        '| B2–B0 NN/PV | Thiếu baseline B0; không dùng gold dev để tự tạo B0 |',
        '| B3–B2 NN42 | Thiếu B3 ZIP |',
        '| RoBERTa–BERT | Không có ZIP RoBERTa local; split mới PV236 khác BERT cũ PV231, không tự cắt giao ID |',
        '| NN seed42 envmatch | Đã có report/verification ở origin/mdat-week4 (1db86b3), chưa merge main; còn thiếu ZIP local để chấm CI |', '',
        'Fetch ngày05/12: origin/mdat-week5 tại3ff11e9 đã có report test-inference không gold; hai nhánh Dat chưa merge main. Đây là bằng chứng báo cáo từ Git, không phải ZIP predictions mới trong workspace.', '',
        'Các cặp thiếu phải để trống, không thay bằng số trung bình trong báo cáo cũ. MAE parity với công cụ cũ hiện kiểm bằng test tổng hợp; chưa có PV42 thật để đối chiếu.', '',
        '## Ảnh hưởng đến kết luận cũ', '',
        'Chưa tự sửa `docs/RESULTS.md`: bộ ZIP hiện có chỉ hỗ trợ NN42 và selector tuần4.',
        'Chưa có CI cho B2–B1 PV hoặc B2–B0; không dùng kết quả NN42 thay kết luận ba seed.',
        'Đã chọn protocol exploratory và fixed-fitted-seed CI; giữ kết luận recipe cũ, không diễn giải CI như bằng chứng confirmatory hoặc nhiễu training-seed.', '',
        'Định nghĩa, lựa chọn protocol và giới hạn: [report Cương](Cuong.md).']
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    main()
