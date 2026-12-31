"""Sinh ba notebook Kaggle của hệ dat-final từ `src/compartment/data.py`, `pair_model.py`, `llm_model.py` và `final_system.json`.

    python -X utf8 scripts/final/dat/build_notebooks.py

Sửa code thì sửa ở các file .py rồi sinh lại, không sửa tay trong notebook.
"""
import ast
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SYSTEM = json.loads((HERE / 'final_system.json').read_text(encoding='utf-8'))

SETUP = '''from pathlib import Path
import importlib.metadata, json, os, subprocess, sys, time
{install}import torch
for package in ('torch', 'transformers', 'tokenizers', 'pandas'{extra}): print(package, importlib.metadata.version(package))
GPUS = list(range(torch.cuda.device_count())); print('GPU', [torch.cuda.get_device_name(i) for i in GPUS])
'''
INSTALL = "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'bitsandbytes', 'accelerate'], check=True)  # LLM chạy 4-bit\n"

TRAIN_INTRO = '''# Hệ dat-final, bước 1: huấn luyện model cặp theo 5 fold

Mỗi model đọc cặp (cụm từ, câu) và học chung NN với PV. Chạy đủ 5 epoch rồi lấy epoch cuối, không chọn checkpoint.

1. Add Input: `minhdat27/cosense-data` (tiếng Anh) và `minhdat27/cosense-max-inputs` (tiếng Đức).
2. Bật **GPU T4 x2** và **Internet**.
3. Chọn `RUN` ở ô dưới rồi **Save Version, Save & Run All**. Xong sẽ in `TRAIN_COMPLETE`.

Output gồm `oof_*.tsv` (dự đoán trên fold giữ ra, không có câu) và `models/`, dùng cho notebook dự đoán.'''

TRAIN_HEAD = '''RUN = {first!r}  # một trong: {names}
RUNS = {runs!r}
SMOKE = False    # True: vài câu, 1 epoch, để kiểm môi trường
if not GPUS: raise RuntimeError('Chưa bật GPU: Settings, Accelerator, GPU T4 x2.')
WORK, ROOT = '/kaggle/working', '/kaggle/input'
sys.path.insert(0, WORK); import dat_final as lib
from huggingface_hub import snapshot_download
configs = sorted({{c for c, _ in RUNS[RUN]}}); data = lib.load_all(ROOT, sorted({{d for c in configs for d in lib.CONFIGS[c]['ds']}}))
Path(WORK, 'folds.json').write_text(json.dumps({{k: lib.make_folds(v) for k, v in data.items()}}), encoding='utf-8')
for name in sorted({{lib.CONFIGS[c]['backbone'] for c in configs}}):  # tải trước để hai tiến trình không tranh nhau
    snapshot_download(name, allow_patterns=['*.json', '*.model', '*.txt', 'model.safetensors', *(['pytorch_model.bin'] if 'deberta' in name else [])]); print('MODEL_READY', name, flush=True)
SLOTS = GPUS
JOBS = [(f'{{c}}_seed{{s}}_fold{{f}}', 'job', dict(root=ROOT, out_dir=WORK, name=c, seed=s, fold=f, folds_path=WORK+'/folds.json', smoke=SMOKE)) for c, s in RUNS[RUN] for f in range(5)]
print(len(JOBS), 'lượt', {{k: len(v) for k, v in data.items()}})
'''

SCHEDULER = '''# Mỗi ô GPU một tiến trình; log đầy đủ ở logs/
W = Path(WORK); (W/'logs').mkdir(exist_ok=True); todo, active, failed, start = list(JOBS), {}, [], time.time()
while todo or active:
    for g in SLOTS:
        if g in active or not todo: continue
        tag, mode, arg = todo.pop(0); log = open(W/f'logs/{tag}.log', 'w', encoding='utf-8')
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), PYTHONUTF8='1', TOKENIZERS_PARALLELISM='false')
        active[g] = (subprocess.Popen([sys.executable, str(W/'dat_final.py'), mode, json.dumps(arg)], stdout=log, stderr=subprocess.STDOUT, env=env), tag, log); print('START', tag, 'GPU', g, flush=True)
    time.sleep(5)
    for g, (process, tag, log) in list(active.items()):
        if process.poll() is None: continue
        log.close(); active.pop(g); text = (W/f'logs/{tag}.log').read_text(encoding='utf-8', errors='replace')
        print('\\n'.join(l for l in text.splitlines() if l.startswith(('READY', 'EPOCH', 'FEATURES', 'RIDGE', 'JOB_DONE'))), flush=True)
        if process.returncode: failed.append(tag); print('FAILED', tag, text[-2500:], flush=True)
print('ĐÃ CHẠY', len(JOBS), 'lượt,', round((time.time()-start)/60), 'phút, lỗi:', failed)
if failed: raise RuntimeError(failed)
'''

TRAIN_TAIL = '''import pandas as pd
table = pd.concat([lib.summarize(WORK, configs, s) for s in sorted({s for _, s in RUNS[RUN]})]); table.to_csv(W/'summary.csv', index=False)
print(table[table.epoch == table.epoch.max()].round(4).to_string(index=False)); print('TRAIN_COMPLETE')
'''

LLM_INTRO = '''# Hệ dat-final, bước 2: đặc trưng từ LLM mở

LLM được giữ nguyên, chạy 4-bit, trả lời câu hỏi "đóng góp bao nhiêu, 0 đến 5". Hidden state ở token cuối đi vào ridge.

1. Add Input: `minhdat27/cosense-data` (tiếng Anh) và `minhdat27/cosense-max-inputs` (tiếng Đức).
2. Bật **GPU T4 x2** và **Internet**.
3. Chọn `RUN` ở ô dưới rồi **Save Version, Save & Run All**. Xong sẽ in `LLM_COMPLETE`.

Output là `feat_*.npz`: đặc trưng câu train, dùng cho notebook dự đoán.

**Chấm ngoài fold:** Add Input output của các lượt trên, đặt `RUN = 'ridge'` (chạy được không cần GPU). Output là `oof_llm*.tsv`: dự đoán của thành viên LLM, và hai bản chỉ có câu / chỉ có cụm từ để đo ảnh hưởng của ngữ cảnh.'''

LLM_HEAD = '''RUN = {first!r}  # một trong: {names}
RUNS = {runs!r}
LLMS = {llms!r}  # các LLM vào hệ, dùng cho RUN = 'ridge'
SMOKE = False    # True: vài câu mỗi fold, để kiểm môi trường
WORK, ROOT = '/kaggle/working', '/kaggle/input'
sys.path.insert(0, WORK); import dat_final as lib
from huggingface_hub import snapshot_download
Path(WORK, 'folds.json').write_text(json.dumps({{k: lib.make_folds(v) for k, v in lib.load_all(ROOT, ['en-nn', 'en-pv', 'de-nn', 'de-pv']).items()}}), encoding='utf-8')
if RUN != 'ridge' and not GPUS: raise RuntimeError('Chưa bật GPU: Settings, Accelerator, GPU T4 x2.')
for name in RUNS[RUN]:
    c = lib.LLMS[name]; snapshot_download(c['repo'], revision=c['revision'], allow_patterns=['*.json', '*.txt', '*.model', '*.jinja', 'model*.safetensors']); print('MODEL_READY', name, flush=True)
SLOTS = [','.join(map(str, GPUS))] if RUN == 'ridge' or any(lib.LLMS[n].get('split') for n in RUNS[RUN]) else GPUS  # model lớn chia ra cả hai GPU
JOBS = [(name, 'llm', dict(root=ROOT, out_dir=WORK, name=name, folds_path=WORK+'/folds.json', smoke=SMOKE)) for name in RUNS[RUN]]
if RUN == 'ridge': JOBS = [('ridge', 'ridge', dict(root=ROOT, out_dir=WORK, names=LLMS, feature_root=ROOT))]
'''

LLM_TAIL = '''print(sorted(p.name for p in W.iterdir() if p.suffix in ('.npz', '.tsv'))); print('LLM_COMPLETE')
'''

PREDICT_INTRO = '''# Hệ dat-final, bước 3: dự đoán file test và ghi `submission.zip`

1. Add Input output của các notebook: {kernels}; Dataset {datasets}; và `minhdat27/cosense-data`, `minhdat27/cosense-max-inputs`.
2. Add Input Dataset **riêng tư** chứa file test của BTC, tên `[en|de]-[nn|pv]-test.tsv`. Có file nào dự đoán file đó. Tên khác thì điền đường dẫn vào `TEST_FILES`.
3. Bật **GPU T4 x2** và **Internet**, Run All, chờ dòng `SUBMISSION_READY`. File nộp: `/kaggle/working/submission.zip`.

Notebook tự dừng khi thiếu fold, khi file test còn cột nhãn, hoặc khi model không tái lập được dự đoán lúc huấn luyện.

**Tổng duyệt:** đặt `REHEARSAL = True`. Notebook lấy vài trăm câu train, bỏ nhãn, dự đoán rồi ghi `rehearsal.zip`. File này không dùng để nộp.

**Không tải được LLM trong ngày thi:** đặt `PAIRS_ONLY = True` rồi chạy lại. Hệ chỉ còn model cặp, điểm thấp hơn nhưng vẫn có file nộp.'''

PREDICT = '''REHEARSAL = False  # True: tổng duyệt bằng câu train đã bỏ nhãn
PAIRS_ONLY = False  # True: bỏ LLM, chỉ dùng model cặp. Dự phòng khi ngày thi không tải được LLM; điểm thấp hơn
TEST_FILES = {{}}    # để trống: tự tìm *-test.tsv. Hoặc điền {{'en-nn': '/kaggle/input/...'}}
USE = {use!r}  # trọng số của từng thành viên
LLMS = {llms!r}
RUNS = {runs!r}  # các lượt huấn luyện phải có, mỗi lượt 5 fold
for members in USE.values():
    if PAIRS_ONLY: members.pop('llm')
WORK, ROOT = Path('/kaggle/working'), Path('/kaggle/input')
sys.path.insert(0, str(WORK)); import dat_final as lib
import csv, shutil, tempfile
if not GPUS: raise RuntimeError('Chưa bật GPU: Settings, Accelerator, GPU T4 x2.')
start = time.time(); device = torch.device('cuda'); train = lib.load_all(ROOT, sorted(USE))

tests = {{k: Path(v) for k, v in TEST_FILES.items()}}
for ds in USE:
    hits = sorted(ROOT.rglob(f'{{ds}}-test.tsv'))
    if ds not in tests and len(hits) > 1: raise ValueError(f'{{ds}}: thấy {{len(hits)}} file test, điền TEST_FILES')
    if ds not in tests and hits: tests[ds] = hits[0]
scratch = Path(tempfile.mkdtemp())  # nằm ngoài /kaggle/working để câu của dữ liệu không lọt vào output
if REHEARSAL:
    tests = {{}}
    for ds, rows in train.items():
        keep = {{r['context_id'] for r in rows[::max(1, len(rows)//300)]}}; tests[ds] = scratch/f'{{ds}}-rehearsal.tsv'
        with open(sorted(ROOT.rglob(f'{{ds}}-train.tsv'))[0], encoding='utf-8-sig', newline='') as f, open(tests[ds], 'w', encoding='utf-8', newline='') as g:
            reader = csv.DictReader(f, delimiter='\\t'); drop = {{*lib.SCHEMAS[ds[3:]]['labels'], *lib.SCHEMAS[ds[3:]]['std']}}
            writer = csv.DictWriter(g, [c for c in reader.fieldnames if c not in drop], delimiter='\\t', lineterminator='\\n', extrasaction='ignore'); writer.writeheader(); writer.writerows(r for r in reader if r['ContextID'] in keep)
if not tests: raise FileNotFoundError('Không thấy file *-test.tsv nào. Add Input file test của BTC, hoặc đặt REHEARSAL = True.')
lib.read_tests(tests); print('Dự đoán:', {{k: str(v) for k, v in tests.items()}}, '| không có file test:', sorted(set(USE)-set(tests)), flush=True)

# Model cặp: đủ fold, và mỗi loại phải tái lập được dự đoán đã lưu lúc huấn luyện
needed = {{m for ds in tests for m in USE[ds]}}; runs = [k for k in RUNS if k[0] in needed]; models = {{k: v for k, v in lib.find_models(ROOT).items() if k[:2] in runs}}
lib.check_models(models, runs); print(len(models), 'model cặp', flush=True)
first = {{}}
for key in sorted(models): first.setdefault(key[0], key)
lib.parity({{k: models[k] for k in first.values()}}, ROOT, ROOT, device, n=len(first))

out = WORK/('rehearsal.zip' if REHEARSAL else 'submission.zip')
llm = lambda rows: lib.llm_predict(LLMS, ROOT, train, rows, device)
results = lib.predict_all(tests, models, USE, RUNS, out, device, llm)
shutil.rmtree(scratch)
if REHEARSAL:  # câu train nên phải khớp nhãn rõ; lẫn cột thì tương quan chỉ khoảng 0,1 đến 0,2
    import numpy as np, pandas as pd
    for ds, (rows, p) in results.items():
        gold = {{r['context_id']: r['labels'] for r in train[ds]}}; y = np.array([gold[r['context_id']] for r in rows]); names = lib.SCHEMAS[ds[3:]]['labels']
        table = pd.DataFrame([[pd.Series(p[:, i]).corr(pd.Series(y[:, j]), method='spearman') for j in range(len(names))] for i in range(len(names))], index=['dự đoán '+n for n in names], columns=['nhãn '+n for n in names])
        print(ds, len(rows), 'câu train, Spearman (không phải điểm thật của hệ)\\n', table.round(3).to_string())
        if any(table.iloc[i, i] < .6 or table.iloc[i, i] < table.iloc[i].max() for i in range(len(names))): raise ValueError(f'{{ds}}: dự đoán không khớp nhãn')
print('REHEARSAL_READY' if REHEARSAL else 'SUBMISSION_READY', out, '(không có LLM)' if PAIRS_ONLY else '', round((time.time()-start)/60, 1), 'phút')
'''


def library():
    source = '\n\n'.join((ROOT / p).read_text(encoding='utf-8') for p in ('src/compartment/data.py', 'scripts/final/dat/pair_model.py', 'scripts/final/dat/llm_model.py'))
    ast.parse(source)
    return '%%writefile /kaggle/working/dat_final.py\n' + source


def notebook(intro, cells):
    for c in cells:
        if not c.startswith('%%'): ast.parse(c)
    code = [dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=c.splitlines(keepends=True)) for c in cells]
    return dict(cells=[dict(cell_type='markdown', metadata={}, source=intro.splitlines(keepends=True)), *code],
                metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'), language_info=dict(name='python')), nbformat=4, nbformat_minor=4)


def build():
    plain, with_llm = SETUP.format(install='', extra=''), SETUP.format(install=INSTALL, extra=", 'bitsandbytes', 'accelerate'")
    pairs = {k: [tuple(x) for x in v] for k, v in SYSTEM['pair_runs'].items()}; llms = {**SYSTEM['llm_runs'], 'ridge': []}
    head = lambda text, runs: text.format(first=next(iter(runs)), names=', '.join(runs), runs=runs, llms=SYSTEM['llms'])
    kernels = ', '.join(f'`{k}`' for k in SYSTEM['kernels'])
    return {
        'DAT_FINAL_TRAIN_kaggle.ipynb': notebook(TRAIN_INTRO, [plain, library(), head(TRAIN_HEAD, pairs), SCHEDULER, TRAIN_TAIL]),
        'DAT_FINAL_LLM_kaggle.ipynb': notebook(LLM_INTRO, [with_llm, library(), head(LLM_HEAD, llms), SCHEDULER, LLM_TAIL]),
        'DAT_FINAL_PREDICT_kaggle.ipynb': notebook(PREDICT_INTRO.format(kernels=kernels, datasets=', '.join(f'`{d}`' for d in SYSTEM['datasets'])), [with_llm, library(), PREDICT.format(use=SYSTEM['use'], llms=SYSTEM['llms'], runs=sorted(x for v in pairs.values() for x in v))]),
    }


if __name__ == '__main__':
    for name, nb in build().items():
        with open(ROOT / 'notebooks' / name, 'w', encoding='utf-8', newline='\n') as f:
            f.write(json.dumps(nb, ensure_ascii=False, indent=1) + '\n')
        print(name)
