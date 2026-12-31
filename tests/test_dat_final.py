"""Hệ dat-final: ghép cặp, vị trí cụm tiếng Đức, fold, thành viên LLM, trung bình và file nộp."""
from pathlib import Path
import json
import zipfile

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
torch = pytest.importorskip('torch')
pytest.importorskip('transformers')


@pytest.fixture(scope='module')
def lib():
    ns = {'__name__': 'dat_final'}
    for name in ('src/compartment/data.py', 'scripts/final/dat/pair_model.py', 'scripts/final/dat/llm_model.py'):
        exec(compile((ROOT / name).read_text(encoding='utf-8'), name, 'exec'), ns)
    return ns


@pytest.fixture(scope='module')
def tok(tmp_path_factory):
    from transformers import BertTokenizerFast
    words = '[PAD] [UNK] [CLS] [SEP] [MASK] flea market the busy was a very long word turn off up he it light .'.split()
    path = tmp_path_factory.mktemp('tok') / 'vocab.txt'
    path.write_text('\n'.join(words), encoding='utf-8')
    return BertTokenizerFast(str(path))


def nn_row(lib, context, cid='1', target='flea market'):
    r = dict(context_id=cid, task='nn', target=target, part1=target.split()[0], part2=target.split()[1], context=context, labels=[1., 4.], lang='en', ds='en-nn')
    r.update(lib['align'](r))
    return r


def test_pair_masks_cover_expression_and_sentence(lib, tok):
    e = lib['encode_pair'](nn_row(lib, 'the busy flea market was light .'), tok, 64)
    words = tok.convert_ids_to_tokens(e['ids'])
    picked = [[w for w, on in zip(words, m) if on] for m in e['masks']]
    assert e['located'] and picked == [['flea'], ['market'], ['flea'], ['market']]
    # hai mặt nạ đầu nằm ở phần cụm từ, hai mặt nạ sau nằm trong câu
    sep = words.index('[SEP]')
    assert max(np.flatnonzero(e['masks'][0])) < sep < min(np.flatnonzero(e['masks'][2]))


def test_sentence_is_still_read_when_expression_is_not_found(lib, tok):
    e = lib['encode_pair'](nn_row(lib, 'the market was busy .'), tok, 64)
    assert not e['located'] and e['masks'][2] == e['masks'][0]
    assert 'busy' in tok.convert_ids_to_tokens(e['ids'])


def test_long_sentence_keeps_the_expression(lib, tok):
    text = ' '.join(['very long word'] * 60 + ['flea market'] + ['very long word'] * 60)
    e = lib['encode_pair'](nn_row(lib, text), tok, 64)
    assert e['cropped'] and e['located'] and len(e['ids']) <= 64


@pytest.mark.parametrize('sentence, expected', [
    ('Er ist gestern abgehauen.', ['abgehauen']), ('Er wollte abzuhauen versuchen.', ['abzuhauen']),
    ('Dann haut er einfach ab.', ['haut', 'ab']), ('Ob er abhaut, ist unklar.', ['abhaut'])])
def test_german_particle_verbs_are_located(lib, sentence, expected):
    r = dict(context=sentence, part1='hauen', part2='ab', task='pv', target='abhauen', lang='de')
    spans = lib['german_spans'](r)
    assert list(dict.fromkeys(sentence[s:e] for s, e in spans)) == expected


def test_german_compound_and_missing_verb(lib):
    r = dict(context='Die Abiturzeugnisse kamen.', part1='Abitur', part2='Zeugnis', task='nn', target='Abiturzeugnis', lang='de')
    assert {r['context'][s:e] for s, e in lib['german_spans'](r)} == {'Abiturzeugnisse'}
    assert lib['german_spans'](dict(context='Nichts davon.', part1='hauen', part2='ab', task='pv', target='abhauen', lang='de')) is None


def test_folds_never_split_an_expression_or_a_duplicate(lib):
    rows = [dict(context_id=f'{t}-{i}', target=f'w{t} x', context=f'sentence {t} {i} about something', labels=[t % 5, 1.]) for t in range(40) for i in range(3)]
    rows[0]['context'] = rows[-1]['context'] = 'one shared sentence'
    folds = lib['make_folds'](rows)
    assert set(folds) == {r['target'] for r in rows} and set(folds.values()) == set(range(5))
    assert folds[rows[0]['target']] == folds[rows[-1]['target']]


def test_file_in_codabench_format(lib, tmp_path):
    rows = [dict(context_id='9'), dict(context_id='3')]
    out = tmp_path / 'submission.zip'
    lib['write_zip'](out, {'en-nn': (rows, np.array([[1., 2.], [-1., 7.]])), 'de-pv': (rows, np.array([[1.], [2.]]))})
    with zipfile.ZipFile(out) as z:
        assert z.namelist() == ['en-nn-pred.tsv', 'de-pv-pred.tsv']
        assert z.read('en-nn-pred.tsv').decode() == '9\t1.000000\t2.000000\n3\t0.000000\t5.000000\n'
    with pytest.raises(AssertionError):
        lib['write_zip'](out, {'en-pv': (rows, np.array([[np.nan], [1.]]))})
    with pytest.raises(AssertionError):
        lib['write_zip'](out, {'en-pv': ([rows[0], rows[0]], np.array([[1.], [1.]]))})


PV_TEST = 'ContextID\tParticleVerb\tBase\tParticle\tContext\n1\tturn off\tturn\toff\tturn off the light .\n2\tturn off\tturn\toff\the was turn off .\n'


def test_prediction_averages_within_then_between_members(lib, tmp_path, monkeypatch):
    path = tmp_path / 'en-pv-test.tsv'
    path.write_text(PV_TEST, encoding='utf-8')
    models = {('A', 42, k): (None, dict(value=float(k))) for k in range(5)}  # trung bình 2
    models[('B', 43, 0)] = (None, dict(value=9.))
    monkeypatch.setitem(lib, 'predict_with', lambda folder, cfg, data, device: {ds: np.array([[cfg['value']], [cfg['value']+1]]) for ds in data})
    llm = lambda data: {ds: np.array([[5.], [0.]]) for ds in data}
    run = lambda members, runs: lib['predict_all']({'en-pv': path}, models, {'en-pv': members}, runs, tmp_path / 's.zip', 'cpu', llm)['en-pv'][1][:, 0]
    np.testing.assert_allclose(run(dict(A=1, llm=2), [('A', 42)]), [4, 1])  # (2+2*5)/3 và (3+2*0)/3
    # model ngoài danh sách bị bỏ qua, model trong danh sách mà thiếu thì dừng
    models[('A', 7, 0)] = (None, dict(value=100.))
    np.testing.assert_allclose(run(dict(A=1, llm=2), [('A', 42), ('B', 43)]), [4, 1])
    with pytest.raises(ValueError, match='chỉ có fold'):
        run(dict(A=1, B=1), [('A', 42), ('B', 43)])
    with pytest.raises(ValueError, match='Thiếu model'):
        run(dict(A=1), [('A', 42), ('A', 44)])


def test_labelled_file_is_rejected(lib, tmp_path):
    path = tmp_path / 'en-pv-train.tsv'
    path.write_text('ContextID\tParticleVerb\tBase\tParticle\tAvg\tStd\tContext\n1\tturn off\tturn\toff\t1\t1\tturn off .\n', encoding='utf-8')
    with pytest.raises(ValueError, match='cột nhãn'):
        lib['read_tests']({'en-pv': path})


# ---------- thành viên LLM ----------

def test_llm_questions_match_outputs_and_type_question_hides_the_sentence(lib):
    de = dict(lang='de', task='pv', target='abhauen', part1='hauen', part2='ab', context='Er haut ab.')
    for r, n in ((nn_row(lib, 'the busy flea market was light .'), 2), (de, 1)):
        with_sentence, only_type = lib['questions'](r, True), lib['questions'](r, False)
        assert len(with_sentence) == len(only_type) == n
        assert all(r['context'] in q for q in with_sentence) and not any(r['context'] in q for q in only_type)
        assert len(set(with_sentence)) == n


def ridge_data(n=60, d=8):
    """Hai bộ có cùng quy luật nhưng nhãn khác thang, như tiếng Anh và tiếng Đức."""
    rng = np.random.default_rng(0)
    x, part = rng.normal(size=(n, d)), np.repeat(['de', 'en'], n // 2)
    y = x @ rng.normal(size=d)
    return x, np.where(part == 'de', y + 2, 10 * y - 30), np.tile(np.arange(5), n // 5), part


def test_out_of_fold_ridge_never_uses_held_out_labels(lib):
    x, y, fold, part = ridge_data()
    cpu = torch.device('cpu')
    run = lambda labels: lib['ridge_oof']([[x], [x[:, ::-1].copy()]], {'llm': {'a': [1, 0], 'b': [.5, .5]}}, labels, fold, part, cpu)['llm'][0]
    p = run(y)
    changed = y.copy()
    changed[fold == 2] += 100
    q = run(changed)
    np.testing.assert_allclose(p[fold == 2], q[fold == 2])
    assert not np.allclose(p[fold == 1], q[fold == 1])
    for k in ('de', 'en'):  # mỗi bộ trả về đúng thang của mình
        assert np.abs(p - y)[part == k].mean() < .2 * y[part == k].std()


def test_ridge_for_new_sentences_keeps_order_and_scale(lib):
    x, y, fold, part = ridge_data()
    a = np.arange(60) % 6 != 0
    p, (mix, alpha) = lib['ridge_fit_predict']([[x[a]]], {'một nhóm': [1.]}, y[a], fold[a], part[a], [[x[~a]]], part[~a], torch.device('cpu'))
    assert alpha in lib['ALPHAS'] and np.corrcoef(p, y[~a])[0, 1] > .99
    assert np.abs(p - y[~a])[part[~a] == 'en'].mean() < .2 * y[part == 'en'].std()


def test_llm_mix_is_chosen_from_the_training_folds(lib):
    names = ['qwen3-8b', 'nemo-12b', 'small-24b']
    mixes = lib['llm_mixes'](names)
    assert len(mixes) == 12 and all(len(w) == 6 and np.isclose(w.sum(), 1) for w in mixes.values())
    np.testing.assert_allclose(mixes['2 LLM lớn nhất, câu 3:1'], [0, 0, .375, .125, .375, .125])
    assert all(w[1::2].sum() == 0 for w in lib['llm_mixes'](names, 'llm-ctx').values()) and all(w[::2].sum() == 0 for w in lib['llm_mixes'](names, 'llm-type').values())
    x, y, fold, part = ridge_data()  # nhóm đầu là nhiễu, nhóm sau có tín hiệu: CV phải chọn nhóm sau
    noise = np.random.default_rng(3).normal(size=x.shape)
    _, chosen = lib['ridge_oof']([[noise], [x]], {'llm': {'nhiễu': [1, 0], 'tín hiệu': [0, 1]}}, y, fold, part, torch.device('cpu'))['llm']
    assert [name for name, _ in chosen] == ['tín hiệu'] * 5


def test_llm_member_stops_when_features_do_not_match(lib, tmp_path, monkeypatch):
    rng = np.random.default_rng(1)
    train = {ds: [dict(context_id=f'{t}-{i}', target=f'w{t} x', context=f'sentence {t} {i}', labels=[t % 6]) for t in range(20) for i in range(3)] for ds in ('de-pv', 'en-pv')}
    tests = {'en-pv': [dict(context_id='new', target='z x', context='another sentence')]}
    known = {(ds, r['context_id']): rng.normal(size=(1, 4, 6)) for ds in train for r in train[ds] + tests['en-pv']}
    stack = lambda ds, rows: np.stack([known[ds, r['context_id']] for r in rows]).astype(np.float16)
    def save(order):
        for ds, rows in train.items(): np.savez(tmp_path / f'feat_m_{ds}.npz', ids=np.array([r['context_id'] for r in rows[::order]]), ctx=stack(ds, rows[::order]), type=stack(ds, rows[::order]))
    fresh = lambda shift: lambda name, data, device, path=None: {ds: dict(ctx=stack(ds, rows)+shift, type=stack(ds, rows)) for ds, rows in data.items()}
    monkeypatch.setitem(lib['LLMS'], 'm', dict(size=1.))
    run = lambda: lib['llm_predict'](['m'], tmp_path, train, tests, torch.device('cpu'), probe=4)
    save(1)
    monkeypatch.setitem(lib, 'llm_features', fresh(0))
    out = run()
    assert list(out) == ['en-pv'] and out['en-pv'].shape == (1, 1)
    monkeypatch.setitem(lib, 'llm_features', fresh(30))
    with pytest.raises(ValueError, match='lệch'):
        run()
    save(-1)
    with pytest.raises(ValueError, match='không khớp file train'):
        run()


def test_each_llm_runs_apart_and_its_download_is_deleted(lib, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(lib['tempfile'], 'tempdir', str(tmp_path / 'tmp'))
    (tmp_path / 'tmp').mkdir()
    script = tmp_path / 'fake.py'
    script.write_text("""import json, os, pickle, sys
from pathlib import Path
import numpy as np
job = json.loads(sys.argv[2]); hub = Path(os.environ['HF_HUB_CACHE']); (hub / 'blobs').mkdir(parents=True); (hub / 'blobs' / 'weights').write_bytes(b'x' * 1000)
assert sys.argv[1] == 'features' and hub.is_relative_to(job['folder'])
for ds, rows in pickle.loads(Path(job['folder'], 'rows.pkl').read_bytes()).items(): np.savez(Path(job['folder'], ds + '.npz'), ctx=np.array([r['v'] for r in rows]))
print('FEATURES', job['name']); print('noise'); sys.exit('tải hỏng' if job['name'] == 'bad' else 0)
""", encoding='utf-8')
    run = lambda name: lib['llm_features_apart'](name, {'en-pv': [dict(v=3), dict(v=5)]}, torch.device('cpu'), script=script)
    assert run('good')['en-pv']['ctx'].tolist() == [3, 5]
    shown = capsys.readouterr().out
    assert 'FEATURES good' in shown and 'noise' not in shown
    with pytest.raises(RuntimeError, match='tải hỏng'):
        run('bad')
    assert not list((tmp_path / 'tmp').iterdir())  # không còn model hay câu nào sót lại


# ---------- notebook ----------

def test_notebooks_are_generated_from_the_current_code():
    import runpy
    built = runpy.run_path(str(ROOT / 'scripts/final/dat/build_notebooks.py'))['build']()
    for name, nb in built.items():
        assert json.loads((ROOT / 'notebooks' / name).read_text(encoding='utf-8')) == json.loads(json.dumps(nb)), f'{name}: chạy lại build_notebooks.py'
        assert all(c.get('outputs', []) == [] for c in nb['cells'])
    predict = ''.join(built['DAT_FINAL_PREDICT_kaggle.ipynb']['cells'][-1]['source'])
    assert predict.startswith('REHEARSAL = False') and 'PAIRS_ONLY = False' in predict
