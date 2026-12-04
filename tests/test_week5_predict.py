"""Catch accidentally reusing dev input in the weekly test rehearsal."""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('task,number', [('nn','01'),('pv','02')])
def test_week5_stops_before_loading_model_for_wrong_input(tmp_path, task, number):
    nb=json.loads((ROOT/f'scripts/week5/dat/{number}_PREDICT_{task.upper()}_TEST_B2_seed43.ipynb').read_text(encoding='utf-8'))
    model=tmp_path/'model'
    model.mkdir()
    tsv=tmp_path/'dev.tsv'
    tsv.write_text('this is not the required test input',encoding='utf-8')
    config=''.join(nb['cells'][1]['source']).replace('MODEL_PATH = r""',f'MODEL_PATH = {model.as_posix()!r}').replace('INPUT_PATH = r""',f'INPUT_PATH = {tsv.as_posix()!r}')
    with pytest.raises(ValueError,match='TSV TEST'):
        exec(config,{})
