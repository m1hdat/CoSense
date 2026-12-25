"""Sinh 4 notebook run cuối của Khang (tuần 8) từ notebook gốc; không sửa notebook gốc.
Chạy: python -X utf8 scripts/week8/khang/build_final_notebooks.py"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).parent / 'notebooks'
GUARD = "if EVALUATE_LOCAL_TEST:\n    raise RuntimeError('{}')\n"


def edit(nb, subs):
    """subs: [(old, new)], mỗi old phải xuất hiện đúng 1 lần trong toàn notebook."""
    for old, new in subs:
        hits = [c for c in nb['cells'] if c['cell_type'] == 'code' and old in ''.join(c['source'])]
        assert len(hits) == 1 and ''.join(hits[0]['source']).count(old) == 1, old
        hits[0]['source'] = (''.join(hits[0]['source']).replace(old, new)).splitlines(keepends=True)


def build(src, name, subs):
    nb = json.loads((ROOT / 'notebooks' / src).read_text(encoding='utf-8'))
    edit(nb, subs)
    for c in nb['cells']:  # không để output cũ
        if c['cell_type'] == 'code': c['outputs'], c['execution_count'] = [], None
    (OUT / name).write_text(json.dumps(nb, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')


for seed in (42, 43, 44):
    if seed == 44: continue  # seed 44 do Đạt chạy
    build('NN_DeBERTaV3_B2_seed42_kaggle.ipynb', f'NN_DeBERTaV3_B2_seed{seed}_FINAL.ipynb', [
        ('\nSEED = 42\n', f'\nSEED = {seed}\n'), ('SMOKE = True\n', 'SMOKE = False\n'),
        ('EVALUATE_LOCAL_TEST = False\n', 'EVALUATE_LOCAL_TEST = True  # run cuối, recipe_final.md mục 4\n'),
        (GUARD.format('Internal test phải đóng trong recipe selection.'), ''),
        (GUARD.format('Internal test phải đóng trước preprocessing gate.'), ''),
        (GUARD.format('Internal test must remain closed during recipe selection.'), ''),
        ("'internal_test_evaluated': False", "'internal_test_evaluated': EVALUATE_LOCAL_TEST"),
        ("PUBLISH_ROOT/'NN_DeBERTaV3_seed42_preprocessing_gate.json'", "PUBLISH_ROOT/f'NN_DeBERTaV3_seed{SEED}_preprocessing_gate.json'"),
        ('resume=RESUME, evaluate_test=False)', 'resume=RESUME, evaluate_test=EVALUATE_LOCAL_TEST)')])
    build('PV_B1_kaggle.ipynb', f'PV_B1_seed{seed}_FINAL.ipynb', [
        ('\nSEED = 42\n', f'\nSEED = {seed}\n'),
        ('EVALUATE_LOCAL_TEST = False  # Chỉ bật sau khi đã khóa recipe trên dev.', 'EVALUATE_LOCAL_TEST = True  # run cuối, recipe_final.md mục 4')])
    print('ok seed', seed)
