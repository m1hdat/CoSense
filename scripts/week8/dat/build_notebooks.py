"""Build four standalone final notebooks with integrated checkpoint replay."""
import ast
import copy
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
NAMES = ('01_NN_B1_DeBERTa_seed44_FINAL.ipynb', '02_NN_B2_DeBERTa_seed44_FINAL.ipynb',
         '03_PV_B1_BERT_seed44_FINAL.ipynb', '04_PV_B2_BERT_seed44_FINAL.ipynb')


def cell(kind, source):
    result = dict(cell_type=kind, metadata={}, source=source.splitlines(keepends=True))
    if kind == 'code':
        ast.parse(source)
        result.update(execution_count=None, outputs=[])
    return result


def read_nb(name):
    return json.loads((ROOT / 'notebooks' / name).read_text(encoding='utf-8'))


def save(name, cells, task, model):
    for item in cells:
        if item['cell_type'] == 'code':
            ast.parse(''.join(item['source']))
            item.update(outputs=[], execution_count=None)
    notebook = dict(cells=cells, nbformat=4, nbformat_minor=4, metadata=dict(
        kernelspec=dict(display_name='Python 3', language='python', name='python3'),
        language_info=dict(name='python'), cosense=dict(week=8, owner='dat', task=task, model=model, seed=44,
                                                       standalone=True, purpose='final' if model != 'PREDICT' else 'dev_replay')))
    (HERE / name).write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')


def comparison_helpers():
    source = (ROOT / 'scripts/week7/dat/predict_replay.py').read_text(encoding='utf-8')
    tree = ast.parse(source)
    return '\n\n'.join(ast.get_source_segment(source, node) for node in tree.body
                         if isinstance(node, ast.FunctionDef) and node.name == 'compare_dev_replay')


def build_training(task, variant, name):
    family = 'DeBERTaV3' if task == 'nn' else 'BERT'
    base = read_nb(f'NN_DeBERTaV3_{variant}_seed42_kaggle.ipynb' if task == 'nn' else f'PV_{variant}_kaggle.ipynb')
    setup, data, metrics, neural = [copy.deepcopy(base['cells'][i]) for i in (2, 6, 7, 8)]
    cells = [cell('markdown', f'''# CoSense · FINAL / {task.upper()} {variant} / seed 44

**Tuần 8 · Đạt · {family} · một notebook = một full run.**

1. Upload notebook này lên Kaggle. Bật **GPU + Internet**.
2. Add Input: **`minhdat27/cosense-data`**, cùng bundle 504 NN / 231 PV đã dùng tuần 7.
3. Chọn **Save Version → Save & Run All**. Không cần đổi seed, backbone hoặc cờ test.

Luồng chạy: `ENV → RECIPE/DATA → TRAIN → DEV+INTERNAL TEST → RELOAD/REPLAY → VERIFIED ZIP`.
Smoke Khang đã chạy: https://www.kaggle.com/code/thaonguyencute/smoke-b1-debrta-nn?scriptVersionId=387345505
Smoke đó dùng bản cũ; notebook này nhúng code main mới có dtype guard, không còn khóa seed42. Không tự chạy thêm smoke.

> Đây là 1 trong 12 final run được phép mở **internal test**. Checkpoint vẫn chọn bằng dev;
> không refit, không chọn seed theo test. Internal test không phải test chính thức của cuộc thi.
> Quá trình train không thay head/loss/optimizer/split đã duyệt. Notebook chưa được chạy GPU bởi agent.
'''), cell('markdown', '## 1 · Môi trường\nGiữ PyTorch CUDA của Kaggle; ghi rõ phiên bản thật trong evidence.'), setup,
             cell('code', (HERE / 'final_runtime.py').read_text(encoding='utf-8')),
             cell('markdown', '## 2 · Recipe đã khóa\nChỉ chỉnh `DATA_ROOT` nếu Kaggle đặt Input ở đường dẫn khác. Chạy lại cell train sẽ từ chối ghi đè run cũ.'),
             cell('code', f'''TASK = {task!r}
MODEL = {variant!r}
FAMILY = {family!r}
SEED = 44
SPLIT_SEED = 42
SMOKE = False
EVALUATE_LOCAL_TEST = True
DATA_ROOT = Path(os.environ.get('DATA_ROOT', '/kaggle/input/datasets/minhdat27/cosense-data'))
PUBLISH_ROOT = Path(os.environ.get('COSENSE_PUBLISH_ROOT', '/kaggle/working'))
OUTPUT_ROOT = PUBLISH_ROOT / 'cosense_week8_dat'
RUN_ROOT = OUTPUT_ROOT / f'{{TASK.upper()}}_{{FAMILY}}_{{MODEL}}_seed44_FINAL'
CONFIG = dict(PARAMS, backbone=BACKBONES[TASK][1], revision=BACKBONES[TASK][2],
              seed=SEED, smoke=SMOKE, allow_cpu=False, log_every_batches=20)
if not torch.cuda.is_available():
    raise RuntimeError('Bật GPU trong Kaggle Settings trước khi chạy full.')
if SEED != 44 or SMOKE or not EVALUATE_LOCAL_TEST or SPLIT_SEED != 42:
    raise ValueError('Giữ nguyên final seed44 / split42 / smoke=False / evaluate_test=True.')
print('FINAL_RECIPE:', TASK, MODEL, FAMILY, 'seed44; dev selector; no refit')
print('INPUT:', DATA_ROOT, '| OUTPUT:', RUN_ROOT)
'''), cell('markdown', '## 3 · Code gốc đã nhúng\nKhông cần clone repo hoặc cài package CoSense.'), data, metrics, neural,
             cell('code', comparison_helpers()),
             cell('markdown', '## 4 · Kiểm tra dataset trước khi dùng GPU\nKiểm cả identity manifest và coverage; từ chối bundle 505/236 hoặc split khác.'),
             cell('code', '''import tempfile
if not DATA_ROOT.exists():
    legacy_input = Path('/kaggle/input/cosense-data')
    if legacy_input.is_dir():
        DATA_ROOT = legacy_input
    else:
        raise FileNotFoundError('Add Input minhdat27/cosense-data or set DATA_ROOT to that Dataset folder.')
records, manifest, DATA_PROVENANCE = load_frozen_task(DATA_ROOT, TASK,
    Path(tempfile.gettempdir()) / f'cosense_week8_{TASK}', split_seed=SPLIT_SEED)
IDENTITY = final_identity(TASK, MODEL, CONFIG, manifest)
if len(records) != DATASETS[TASK]['rows']:
    raise ValueError('Wrong dataset row count.')
require_new_run(RUN_ROOT, OUTPUT_ROOT, min_free_gib=14 if TASK == 'nn' else 8)
print('DATA_GATE_PASS:', DATA_PROVENANCE['split_rows'])
print('GPU:', torch.cuda.get_device_name(0))
'''), cell('markdown', '''## 5 · Train đúng một full run

Log từng batch/epoch có loss, dev score và checkpoint. Internal test chỉ được xuất sau khi chọn best checkpoint.
Lỗi/quota/OOM: dừng và giữ nguyên recipe; run chưa xong được giữ lại, không tự train lại hoặc hạ batch.
'''), cell('code', '''require_new_run(RUN_ROOT, OUTPUT_ROOT, min_free_gib=14 if TASK == 'nn' else 8)
RUN_ROOT.mkdir(parents=True, exist_ok=True)
atomic_json(RUN_ROOT / 'FINAL_RUN.json', IDENTITY)
dump(RUN_ROOT / 'data_provenance.json', DATA_PROVENANCE)
STARTED = time.perf_counter()
try:
    trained_model, trained_tokenizer, metadata = train(records, manifest, CONFIG, MODEL,
        RUN_ROOT, resume=None, evaluate_test=EVALUATE_LOCAL_TEST)
except Exception as error:
    atomic_json(RUN_ROOT / 'FAILED.json', dict(stage='training', error_type=type(error).__name__,
                instruction='Preserve run and report to the team; do not change the approved recipe.'))
    raise
TRAIN_SECONDS = time.perf_counter() - STARTED
del trained_model, trained_tokenizer
gc.collect()
torch.cuda.empty_cache()
print('TRAIN_COMPLETE:', round(TRAIN_SECONDS / 60, 2), 'minutes; checkpoint selected by DEV')
'''), cell('markdown', '## 6 · Chứng minh dev/test đủ dòng và reload checkpoint\nTự nạp lại `best.pt`, bỏ gold/Std khỏi input dev, so dự đoán đến 4 chữ số và từng cờ fallback. Test không dùng để chọn hệ.'),
             cell('code', '''from IPython.display import display
SUMMARY = validate_final_results(RUN_ROOT, IDENTITY, read_bundle)
REPLAY = replay_final_dev(RUN_ROOT, records, manifest, IDENTITY, predict_checkpoint, compare_dev_replay)
display(pd.DataFrame(SUMMARY))
print('INTERNAL_TEST_VERIFIED:', DATASETS[TASK]['test'], 'rows')
'''), cell('markdown', '''## 7 · Export có kiểm tra — không train lại

Xuất model ZIP (best checkpoint + tokenizer/config + dev/test), dev results ZIP và test results ZIP riêng.
ZIP không chứa `resume.pt`. Mỗi member được đối chiếu inventory; chỉ ghi READY khi đủ bước.
Để export lại sau lỗi xuất file, chỉ chạy lại cell 6–7; không chạy lại cell 5.
'''), cell('code', '''READY_PATH, READY = export_final_run(RUN_ROOT, PUBLISH_ROOT, IDENTITY, SUMMARY, REPLAY, TRAIN_SECONDS)
from IPython.display import FileLink, display
display(pd.DataFrame([dict(file=item['name'], MiB=round(item['bytes'] / 1024**2, 1)) for item in READY['files']]))
for item in READY['files']:
    display(FileLink(str(PUBLISH_ROOT / item['name'])))
display(FileLink(str(READY_PATH)))
print('FINAL_RUN_READY:', READY_PATH.name)
print('Next: copy immutable saved-version URL, GPU and minutes into report/experiments.')
'''), cell('markdown', '''## 8 · Bàn giao

- Sau khi saved version **Completed**: giữ **model ZIP**, **dev results ZIP**, **test results ZIP**, **READY.json**.
- Ghi link `?scriptVersionId=...`, GPU, số phút và version thư viện vào report/Sheet.
- Results ZIP dùng được với web của nhóm; model ZIP giữ best.pt + tokenizer/config để PREDICT sau này.
- Tải lên Drive/Kaggle Dataset riêng tư; không commit weights, ZIP hoặc predictions có context vào Git.
- `resume.pt` trong thư mục chạy chỉ phục vụ phục hồi khi phiên bị ngắt, không phải file cần chia sẻ.
- `FINAL_RUN_READY` là kiểm chứng trong phiên train. Sau khi chuyển checkpoint sang Dataset, có thể dùng PREDICT của nhóm để kiểm lại bản đã chuyển; chưa tuyên bố bước đó đã chạy.
''')]
    save(name, cells, task, variant)


def main():
    for (task, variant), name in zip((('nn', 'B1'), ('nn', 'B2'), ('pv', 'B1'), ('pv', 'B2')), NAMES):
        build_training(task, variant, name)
    print('Built four final seed44 notebooks with integrated checkpoint replay.')


if __name__ == '__main__':
    main()
