"""Build four full nine-run grid notebooks and preserve the replay notebook."""
import ast
import copy
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def cell(kind, source):
    item = dict(cell_type=kind, metadata={}, source=source.splitlines(keepends=True))
    if kind == 'code':
        ast.parse(source)
        item.update(execution_count=None, outputs=[])
    return item


def shared_cells(base):
    items = [copy.deepcopy(base['cells'][i]) for i in (2, 6, 7, 8)]
    setup = ''.join(items[0]['source'])
    setup = setup.replace("'scipy': ('1.13','2','scipy>=1.13,<2')}",
                          "'scipy': ('1.13','2','scipy>=1.13,<2'), 'sentencepiece': ('0.2','1','sentencepiece>=0.2,<1')}")
    items[0]['source'] = setup.splitlines(keepends=True)
    exporter = ''.join(items[2]['source']).replace("{task.upper()}_{model}_seed", "{task.upper()}_{FAMILY}_{model}_seed")
    items[2]['source'] = exporter.splitlines(keepends=True)
    source = ''.join(items[3]['source'])
    # Same DeBERTa numerical fixes already used by the audited pilot on main.
    source = source.replace('return self.head(torch.cat(pooled,dim=-1))',
                            'return self.head(torch.cat(pooled,dim=-1).to(self.head[1].weight.dtype))')
    source = source.replace('self.encoder=encoder if encoder is not None else AutoModel.from_pretrained(backbone,revision=revision)',
                            "self.encoder=encoder if encoder is not None else AutoModel.from_pretrained(backbone,revision=revision)\n        if backbone == 'microsoft/deberta-v3-base': self.encoder.float()")
    source = source.replace('result=np.concatenate(preds)\n    return result[inverse] if inverse is not None else result',
                            "result=np.concatenate(preds)\n    if not np.isfinite(result).all(): raise FloatingPointError('Non-finite predictions; stop and check model dtype/optimizer.')\n    return result[inverse] if inverse is not None else result")
    items[3]['source'] = source.splitlines(keepends=True)
    return items


def save(name, cells, model):
    for c in cells:
        if c['cell_type'] == 'code':
            ast.parse(''.join(c['source']))
            c['execution_count'] = None
            c['outputs'] = []
    nb = dict(cells=cells, metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'),
                                       language_info=dict(name='python'), cosense=dict(standalone=True, model=model, week=7,
                                                                                  purpose='dev_backbone_grid' if model in ('B1','B2') else 'prediction')),
              nbformat=4, nbformat_minor=4)
    (HERE / name).write_text(json.dumps(nb, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')


def build_training(task, model, index):
    base = json.loads((ROOT / f'notebooks/{task.upper()}_{model}_kaggle.ipynb').read_text(encoding='utf-8'))
    setup, data, artifacts, train_helpers = shared_cells(base)
    embedded = json.loads((HERE/'recipe_final.json').read_text(encoding='utf-8'))
    cells = [cell('markdown', f'''# Week 7: {task.upper()} {model} — 9 full runs, Run All

Add Input minhdat27/cosense-data, enable GPU and Internet, then Save Version / Save & Run All.
This notebook runs BERT, RoBERTa and DeBERTa-v3 sequentially, each at seeds42/43/44.
No smoke, no manual seed changes, no approval JSON required. The ready recipe_final.json
is auto-detected in Input; an identical embedded fallback is provided.
Internal test stays CLOSED because this is still backbone comparison on dev.
There are nine ZIP downloads, one per backbone/seed, containing best.pt, tokenizer/config and dev results.
Optimizer/resume checkpoints are excluded from downloads. Each verified run ZIP is preserved;
its owned scratch directory is cleaned only after ZIP verification. Use one Kaggle session per notebook.
This does not claim the 36-run experiment or GPU runtime has already been completed.
'''), setup,
             cell('code', (HERE / 'grid_runner.py').read_text(encoding='utf-8')),
             cell('code', f'''TASK = '{task}'
MODEL = '{model}'
SMOKE = False
EVALUATE_LOCAL_TEST = False
DATA_ROOT = Path('/kaggle/input/datasets/minhdat27/cosense-data')
CONFIG_PATH = None  # Auto-find recipe_final.json; no pending template is needed.
OUTPUT_ROOT = Path('/kaggle/working')
EMBEDDED_GRID = {embedded!r}
GRID_CONFIG = load_grid_config(DATA_ROOT, EMBEDDED_GRID, CONFIG_PATH)
if SMOKE or EVALUATE_LOCAL_TEST:
    raise ValueError('This notebook runs full dev-only comparisons; keep both flags false.')
print('QUEUE:', TASK, MODEL, 'BERT/RoBERTa/DeBERTaV3 x seeds42/43/44 = 9 FULL runs')
'''), data, artifacts, train_helpers,
             cell('code', '''import tempfile
records, manifest, DATA_PROVENANCE = load_frozen_task(DATA_ROOT, TASK, Path(tempfile.gettempdir())/'week7_input', split_seed=42)
validate_grid_dataset(GRID_CONFIG, TASK, records, manifest)
print('DATA_GATE_PASS:', TASK, {k: len(v) for k, v in manifest['partitions'].items()})
'''), cell('code', '''def release_gpu():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

ALL_RUNS = execute_grid(GRID_CONFIG, TASK, MODEL, records, manifest, DATA_PROVENANCE,
                        OUTPUT_ROOT, train, read_bundle, release_fn=release_gpu)
from IPython.display import FileLink, display
for item in ALL_RUNS:
    display(FileLink(str(OUTPUT_ROOT/item['file'])))
'''), cell('markdown', '''Download the nine ZIPs from the Output of the completed saved version.
Each ZIP includes its dev/results_bundle.zip; no separate results download is required.
QUEUE_STATUS.json and DEV_SUMMARY.csv summarize progress and metrics. A failed run preserves all verified ZIPs;
rerunning validates and skips those ZIPs, while an incomplete scratch run is preserved for explicit recovery.
These are model/results artifacts, not CodaBench submissions. Keep them private and outside Git.
''')]
    save(f'{index:02d}_{task.upper()}_{model}_GRID_week7.ipynb', cells, model)


def build_predict():
    base = json.loads((ROOT / 'notebooks/NN_B2_kaggle.ipynb').read_text(encoding='utf-8'))
    setup, data, artifacts, train_helpers = shared_cells(base)
    io_helpers = (HERE / 'predict_io.py').read_text(encoding='utf-8')
    cells = [cell('markdown', '''# Week 7: PREDICT and dev replay

Run once for NN and once for PV, selecting one full checkpoint/seed at a time.
This notebook does not train or compute test metrics. MODE=replay_dev verifies predictions and fallback
against the corresponding dev results ZIP. MODE=unlabeled writes a submission TSV.
Input model paths must point to your own trusted checkpoint files. Default ALLOW_SMOKE_CHECKPOINT=False.
'''), setup,
             cell('code', '''TASK = 'nn'  # or pv
MODEL = 'B2'  # or B1
FAMILY = 'DeBERTaV3'  # BERT, RoBERTa, DeBERTaV3
SEED = 42
MODE = 'replay_dev'  # or unlabeled
MODEL_PATH = None  # Auto-find the matching expanded model in /kaggle/input; or set an explicit Path.
MODEL_PREFIX = None  # Auto-detect one best.pt; specify a prefix for combined model archives.
RESULTS_PATH = None  # Auto-use MODEL_PATH/dev for expanded Dataset output; or set ZIP/folder explicitly.
INPUT_PATH = Path('')  # Feature-only TSV (required for unlabeled).
DATA_ROOT = Path('/kaggle/input/datasets/minhdat27/cosense-data')
OUTPUT_DIR = Path(f'/kaggle/working/week7_predict_{TASK}_{FAMILY}_{MODEL}_seed{SEED}')
ALLOW_SMOKE_CHECKPOINT = False  # True only for an explicitly labelled smoke replay.
EXPECTED_BACKBONE = {'BERT':'bert-base-uncased','RoBERTa':'FacebookAI/roberta-base','DeBERTaV3':'microsoft/deberta-v3-base'}[FAMILY]
RUN_TAG = f'{TASK.upper()}_{FAMILY}_{MODEL}_seed{SEED}_full'
if MODEL_PATH is None:
    roots = [p.parent for p in Path('/kaggle/input').rglob('best.pt') if p.parent.name == RUN_TAG]
    if len(roots) != 1:
        raise ValueError(f'Attach the output Dataset containing {RUN_TAG}, or set MODEL_PATH explicitly. Found {len(roots)} matching folders.')
    MODEL_PATH = roots[0]
MODEL_PATH = Path(MODEL_PATH)
if RESULTS_PATH is None and MODEL_PATH.is_dir():
    RESULTS_PATH = MODEL_PATH/'dev'
if RESULTS_PATH is not None:
    RESULTS_PATH = Path(RESULTS_PATH)
if not MODEL_PATH.is_file() and not (MODEL_PATH/'best.pt').is_file():
    raise ValueError('Fill MODEL_PATH with the actual checkpoint ZIP or directory.')
if MODE not in ('replay_dev', 'unlabeled'):
    raise ValueError('MODE must be replay_dev or unlabeled.')
if MODE == 'replay_dev' and (RESULTS_PATH is None or not RESULTS_PATH.exists()):
    raise ValueError('RESULTS_PATH must be the matching dev results ZIP or expanded folder.')
if MODE == 'unlabeled' and not INPUT_PATH.is_file():
    raise ValueError('Fill INPUT_PATH with a feature-only TSV.')
'''), data, artifacts, train_helpers, cell('code', io_helpers),
             cell('code', (HERE / 'predict_replay.py').read_text(encoding='utf-8'))]
    save('05_PREDICT_REPLAY_week7.ipynb', cells, 'PREDICT')


if __name__ == '__main__':
    for i, (task, model) in enumerate([('nn', 'B1'), ('nn', 'B2'), ('pv', 'B1'), ('pv', 'B2')], 1):
        build_training(task, model, i)
    build_predict()
    print('Built four full 9-run grid notebooks and one PREDICT/replay notebook.')
