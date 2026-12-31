"""PREDICT 3 seed: tìm model, nối NN + PV, file nộp và chặn đầu vào sai (model giả)."""
import json
from pathlib import Path
import zipfile

import pytest

ROOT = Path(__file__).resolve().parents[1]
CELLS = [''.join(c['source']) for c in json.loads(
    (ROOT / 'notebooks/PREDICT_kaggle.ipynb').read_text(encoding='utf-8'))['cells']]
RUN = next(s for s in CELLS if s.startswith('# Chạy 3 seed'))
ENSEMBLE = next(s for s in CELLS if s.startswith('# ===== Trung bình điểm'))
TAGS = {'nn': 'NN_DeBERTaV3', 'pv': 'PV_BERT'}


def config(tmp_path, **inputs):
    source = CELLS[1].replace("Path('/kaggle/input')", f'Path({str(tmp_path / "input")!r})')
    source = source.replace("Path('/kaggle/working/ensemble')", f'Path({str(tmp_path / "out")!r})')
    for task, path in inputs.items():
        source = source.replace(f"'{task}': r\"\"", f"'{task}': {str(path)!r}", 1)
    return source


def make_models(tmp_path, seeds=(42, 43, 44)):
    for prefix in TAGS.values():
        for seed in seeds:
            folder = tmp_path / f'input/data/{prefix}_B2_seed{seed}_full'
            folder.mkdir(parents=True)
            (folder / 'best.pt').write_bytes(b'x')
    # Backbone khác trong cùng Dataset không được chọn nhầm.
    other = tmp_path / 'input/data/NN_BERT_B2_seed42_full'
    other.mkdir(parents=True)
    (other / 'best.pt').write_bytes(b'x')


def make_inputs(tmp_path):
    nn, pv = tmp_path / 'nn.tsv', tmp_path / 'pv.tsv'
    nn.write_text('ContextID\tCompound\tMod\tHead\tContext\n9\tice cube\tice\tcube\tAn ice cube.\n'
                  '3\thot dog\thot\tdog\tA hot dog.\n', encoding='utf-8')
    pv.write_text('ContextID\tParticleVerb\tBase\tParticle\tContext\n7\ttake off\ttake\toff\tThey take off.\n',
                  encoding='utf-8')
    return nn, pv


def test_blank_inputs_stop(tmp_path):
    with pytest.raises(ValueError, match='REHEARSAL = True'):  # không tự chạy dev rồi ra submission.zip
        exec(config(tmp_path), {})
    with pytest.raises(FileNotFoundError, match='Add Input Dataset dữ liệu'):
        exec(config(tmp_path).replace('REHEARSAL = False', 'REHEARSAL = True'), {})


def test_official_test_files_are_found(tmp_path):
    make_models(tmp_path)
    nn, _ = make_inputs(tmp_path)
    official = tmp_path / 'input/official/en-nn-test.tsv'
    official.parent.mkdir(parents=True)
    official.write_bytes(nn.read_bytes())
    ns = {}
    exec(config(tmp_path), ns)
    assert ns['INPUT_PATHS'] == {'nn': str(official), 'pv': ''} and ns['TASKS'] == ['nn']
    assert not any(ns['DEV_LABELED_PATHS'].values())


def test_missing_seed_stops(tmp_path):
    make_models(tmp_path, seeds=(42, 43))
    nn, _ = make_inputs(tmp_path)
    with pytest.raises(FileNotFoundError, match='NN_DeBERTaV3_B2_seed44_full'):
        exec(config(tmp_path, nn=nn), {})


def run(tmp_path, backbones):
    make_models(tmp_path)
    nn, pv = make_inputs(tmp_path)
    ns = {}
    for source in (config(tmp_path, nn=nn, pv=pv), CELLS[3], CELLS[4], ENSEMBLE):
        exec(source, ns)

    def fake(path, prefix, tsv, task, out, expected_model=None, expected_seed=None):
        assert Path(path).name == f'{TAGS[task]}_B2_seed{expected_seed}_full'
        records = ns['load_records'](tsv, task, labeled=False)
        width = len(ns['SCHEMAS'][task]['labels'])
        frame = ns['prediction_frame'](records, [[expected_seed / 10 + i] * width for i in range(len(records))],
                                       expected_model, expected_seed, 'dev')
        frame['fallback_reason'] = ''
        return frame, dict(backbone=backbones[task])
    ns['run_unlabeled_prediction'] = fake
    exec(RUN, ns)


def test_both_tasks_written_in_input_order_and_zipped(tmp_path):
    run(tmp_path, {'nn': 'microsoft/deberta-v3-base', 'pv': 'bert-base-uncased'})
    assert (tmp_path / 'out/nn/en-nn-pred.tsv').read_text() == '9\t4.3\t4.3\n3\t5.3\t5.3\n'
    assert (tmp_path / 'out/pv/en-pv-pred.tsv').read_text() == '7\t4.3\n'
    with zipfile.ZipFile(tmp_path / 'out/submission.zip') as archive:
        assert sorted(archive.namelist()) == ['en-nn-pred.tsv', 'en-pv-pred.tsv']
    assert json.loads((tmp_path / 'out/nn/ENSEMBLE_MANIFEST.json').read_text())['seeds'] == [42, 43, 44]


def test_wrong_backbone_rejected(tmp_path):
    with pytest.raises(ValueError, match='Sai backbone'):
        run(tmp_path, {'nn': 'bert-base-uncased', 'pv': 'bert-base-uncased'})


def test_half_precision_encoder_becomes_float32():
    # encoder_config DeBERTa ghi float16; không ép kiểu thì head float32 báo lỗi dtype.
    torch = pytest.importorskip('torch')
    from types import SimpleNamespace
    ns = {}
    for index in (3, 4, 5):
        exec(CELLS[index], ns)
    encoder = torch.nn.Linear(4, 4).half()
    encoder.config = SimpleNamespace(hidden_size=4)
    model = ns['Regressor']('x', 2, 'B2', encoder=encoder)
    assert {p.dtype for p in model.parameters()} == {torch.float32}


def test_ready_notebook_matches_builder_and_compiles(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / 'scripts/week9/dat'))
    import build_notebook
    text = build_notebook.TARGET.read_text(encoding='utf-8')
    assert text == build_notebook.build()
    for cell in json.loads(text)['cells']:
        if cell['cell_type'] == 'code':
            compile(''.join(cell['source']), 'cell', 'exec')
