"""4 notebook run cuối của Khang: seed/cờ đúng, không còn guard chặn internal test."""
import json
from pathlib import Path

D = Path(__file__).resolve().parents[1] / 'scripts/week8/khang/notebooks'


def test_final_notebooks_open_test_with_right_seed():
    files = sorted(D.glob('*_FINAL.ipynb'))
    assert len(files) == 4
    for f in files:
        src = '\n'.join(''.join(c['source']) for c in json.loads(f.read_text(encoding='utf-8'))['cells'] if c['cell_type'] == 'code')
        seed = f.name.split('seed')[1][:2]
        assert f'\nSEED = {seed}\n' in src and 'SMOKE = False' in src and 'EVALUATE_LOCAL_TEST = True' in src
        assert "raise RuntimeError('Internal test" not in src
        assert 'evaluate_test=EVALUATE_LOCAL_TEST' in src
