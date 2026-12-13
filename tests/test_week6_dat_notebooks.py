"""Offline checks for Week 6 identity, split guard and artifact names."""
import ast
import json
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'scripts/week6/dat'


@pytest.mark.parametrize('name,task,family,seeds', [
    ('01_BERT_B2_NN_week6.ipynb', 'nn', 'BERT', (43, 44)),
    ('02_BERT_B2_PV_week6.ipynb', 'pv', 'BERT', (43, 44)),
    ('03_RoBERTa_B2_NN_week6.ipynb', 'nn', 'RoBERTa', (42, 43, 44)),
])
def test_contract(name, task, family, seeds):
    n = json.loads((OUT / name).read_text(encoding='utf-8'))
    base = json.loads((ROOT / f'notebooks/{task.upper()}_B2_kaggle.ipynb').read_text(encoding='utf-8'))
    # Tokenization/model/training and split loaders remain identical to current main.
    for i in (6, 8):
        assert n['cells'][i]['source'] == base['cells'][i]['source']
    for c in n['cells']:
        if c['cell_type'] == 'code':
            ast.parse(''.join(c['source']))
            assert c['outputs'] == [] and c['execution_count'] is None
    config = ''.join(n['cells'][4]['source'])
    assert f'ALLOWED_SEEDS = {seeds!r}' in config
    assert '/kaggle/input/datasets/minhdat27/cosense-data' in config
    assert 'SMOKE = False' in config and 'EVALUATE_LOCAL_TEST = False' in config
    assert ('FacebookAI/roberta-base' in config) == (family == 'RoBERTa')
    # Execute the split guard itself against valid and historical partition sizes.
    source = ''.join(n['cells'][10]['source'])
    guard = source[source.index('# Require'):source.index('print(json.dumps')]
    total, dev, historical = {'nn': (3490, 504, 505), 'pv': (1567, 231, 236)}[task]
    for count, accepted in [(dev, True), (historical, False)]:
        scope = dict(TASK=task, records=[None] * total,
                     manifest={'seed': 42, 'partitions': {'dev': [None] * count}})
        if accepted:
            exec(guard, scope)
        else:
            with pytest.raises(ValueError, match='minhdat27/cosense-data'):
                exec(guard, scope)
    if family == 'RoBERTa':
        for i in (4, 12, 16):
            assert '{TASK.upper()}_RoBERTa_B2_seed' in ''.join(n['cells'][i]['source'])
        assert '{task.upper()}_RoBERTa_{model}_seed' in ''.join(n['cells'][7]['source'])
