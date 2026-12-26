"""Chèn ô trung bình 3 seed vào notebooks/PREDICT_kaggle.ipynb (idempotent). Chạy: python -X utf8 scripts/week7/khang/build_predict_ensemble.py"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
NB = ROOT / 'notebooks/PREDICT_kaggle.ipynb'
MARK = '# ===== Trung bình điểm nhiều seed'
src = (Path(__file__).parent / 'ensemble_cell.py').read_text(encoding='utf-8')
nb = json.loads(NB.read_text(encoding='utf-8'))
cell = dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=src.splitlines(keepends=True))
cells = nb['cells']
idx = next((i for i, c in enumerate(cells) if ''.join(c['source']).startswith(MARK)), None)
if idx is None:
    idx = next(i for i, c in enumerate(cells) if c['cell_type'] == 'markdown' and ''.join(c['source']).startswith('## Sau khi'))
    cells.insert(idx, cell)
else:
    cells[idx] = cell
NB.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
print('cell index', idx)
