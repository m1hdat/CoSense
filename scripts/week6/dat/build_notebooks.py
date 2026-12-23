"""Prepare three standalone Week 6 notebooks from the current B2 sources."""
from pathlib import Path
import ast
import json

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
SPECS = [
    ('01_BERT_B2_NN_week6.ipynb', 'nn', 'BERT', (43, 44)),
    ('02_BERT_B2_PV_week6.ipynb', 'pv', 'BERT', (43, 44)),
    ('03_RoBERTa_B2_NN_week6.ipynb', 'nn', 'RoBERTa', (42, 43, 44)),
]


def build(filename, task, family, seeds):
    notebook = json.loads((ROOT / f'notebooks/{task.upper()}_B2_kaggle.ipynb').read_text(encoding='utf-8'))
    notebook['cells'][0]['source'] = [
        f'# Week 6: {family} B2 {task.upper()}\n\n',
        f'Chạy độc lập từng seed: {list(seeds)}. Một saved version = một full run.\n\n',
        'Add Input: frozen data bundle trên main, dev NN 505 / PV 236. '
        'Không dùng bundle cũ 504/231 hoặc input PREDICT tuần 5.\n\n',
        'Bật GPU + Internet. Ba cấu hình đã qua smoke; bản này mặc định SMOKE=False '
        'để Save Version → Save & Run All cho full run. Sau OUTPUTS_READY, tải model/results ZIP '
        'của đúng saved version và lưu link version.\n\n',
        'Giữ EVALUATE_LOCAL_TEST=False. Không đổi split seed hoặc cấu hình training khác.\n',
    ]
    notebook['cells'][3]['source'] = [
        '## Cấu hình\n',
        'Chỉ đổi DATA_ROOT nếu cần, SEED theo danh sách được giao và SMOKE. '
        'Mặc định dùng /kaggle/input; nếu có nhiều bundle, chỉ định đúng thư mục Dataset mới.\n',
    ]
    config = ''.join(notebook['cells'][4]['source'])
    config = config.replace('SEED = 42\n', f'SEED = {seeds[0]}\n', 1)
    # All three received smoke archives passed; prepare the requested full versions.
    config = config.replace("'/kaggle/input'))", "'/kaggle/input/datasets/minhdat27/cosense-data'))")
    config += f"\nALLOWED_SEEDS = {seeds!r}\nEXPECTED_TASK = {task!r}\n"
    config += "if TASK != EXPECTED_TASK or SEED not in ALLOWED_SEEDS:\n    raise ValueError('Sai task hoặc seed được giao tuần 6.')\n"
    config += "if EVALUATE_LOCAL_TEST or RESUME is not None:\n    raise ValueError('Tuần 6: internal test đóng; mỗi run train mới.')\n"
    config += "if RUN_ROOT.exists() and any(RUN_ROOT.iterdir()):\n    raise ValueError('Output đã có dữ liệu; giữ bản cũ và dùng session mới, không tự ghi đè.')\n"
    if family == 'RoBERTa':
        config = config.replace("backbone='bert-base-uncased'", "backbone='FacebookAI/roberta-base'")
        config = config.replace('86b5e0934494bd15c9632b12f734a8a67f723594', 'e2da8e2f811d1448a5b465c236feacd80ffbac7b')
    notebook['cells'][4]['source'] = config.splitlines(keepends=True)
    data = ''.join(notebook['cells'][10]['source'])
    guard = """
# Require the user-selected existing Kaggle bundle before GPU training, including smoke runs.
expected_rows = {'nn': 3490, 'pv': 1567}[TASK]
expected_dev = {'nn': 504, 'pv': 231}[TASK]
if len(records) != expected_rows or len(manifest['partitions']['dev']) != expected_dev:
    raise ValueError('Expected minhdat27/cosense-data: NN3490/dev504, PV1567/dev231. Check DATA_ROOT.')
if manifest.get('seed') != 42 or manifest.get('protocol') == 'paired_seen_unseen':
    raise ValueError('Week 6 requires the primary frozen split seed 42.')
print('USER_SELECTED_BUNDLE_GATE_PASS', TASK, 'rows', len(records), 'dev', expected_dev)
"""
    data = data.replace("print(json.dumps(DATA_PROVENANCE, indent=2))", guard + "\nprint(json.dumps(DATA_PROVENANCE, indent=2))")
    notebook['cells'][10]['source'] = data.splitlines(keepends=True)
    notebook['cells'][17]['source'] = [
        '## Lưu đúng run\n',
        'Sau OUTPUTS_READY, Save Version kèm output. Tải results ZIP, model ZIP và ARTIFACTS.json; '
        'ghi GPU, phiên bản thư viện, thời gian và link saved version. '
        'Đổi SEED rồi chạy lại từ đầu cho seed tiếp theo. Smoke không thay thế full run.\n',
    ]
    if family == 'RoBERTa':
        # Namespace both run folders and every exported filename; training logic stays shared.
        for cell in notebook['cells']:
            if cell['cell_type'] == 'code':
                source = ''.join(cell['source'])
                source = source.replace("{TASK.upper()}_B2_seed", "{TASK.upper()}_RoBERTa_B2_seed")
                source = source.replace("{task.upper()}_{model}_seed", "{task.upper()}_RoBERTa_{model}_seed")
                cell['source'] = source.splitlines(keepends=True)
    for i, cell in enumerate(notebook['cells']):
        if cell['cell_type'] == 'code':
            cell['execution_count'] = None
            cell['outputs'] = []
            ast.parse(''.join(cell['source']), filename=f'{filename}:cell{i}')
    notebook['metadata'].pop('widgets', None)
    path = OUT / filename
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    return path


if __name__ == '__main__':
    for spec in SPECS:
        path = build(*spec)
        print(path.name, path.stat().st_size, 'bytes')
