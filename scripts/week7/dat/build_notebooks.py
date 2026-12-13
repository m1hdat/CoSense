"""Build four Week 7 training templates and one replay/submission notebook."""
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
                                       language_info=dict(name='python'), cosense=dict(standalone=True, model=model, week=7, preparation_only=True)),
              nbformat=4, nbformat_minor=4)
    (HERE / name).write_text(json.dumps(nb, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')


def build_training(task, model, index):
    base = json.loads((ROOT / f'notebooks/{task.upper()}_{model}_kaggle.ipynb').read_text(encoding='utf-8'))
    setup, data, artifacts, train_helpers = shared_cells(base)
    cells = [cell('markdown', f'''# Week 7 preparation: {task.upper()} {model}, seeds 42/43/44

This is a preparation template, not a claim that the final recipe is approved.
Smoke defaults on, BERT is provisional, and internal test stays closed during smoke.
For full runs, attach the real recipe_final.json derived from the merged team-approved recipe.
Do not mark approvals or a merge commit before they exist. See README.md.
Each full saved version runs one seed. Four templates x three seeds = twelve full runs.
'''), setup,
             cell('code', (HERE / 'recipe_gate.py').read_text(encoding='utf-8')),
             cell('code', f'''TASK = '{task}'
MODEL = '{model}'
SEED = 42  # Repeat independently for 43 and 44.
SMOKE = True
PROVISIONAL_FAMILY = 'BERT'  # Smoke only: BERT, RoBERTa, DeBERTaV3.
DATA_ROOT = Path('/kaggle/input/datasets/minhdat27/cosense-data')
RECIPE_PATH = Path('/kaggle/input/recipe-final/recipe_final.json')
OUTPUT_ROOT = Path('/kaggle/working/week7_outputs')
PUBLISH_ROOT = Path('/kaggle/working')
FAMILY, CONFIG, LOCKED_RECIPE = resolve_settings(TASK, MODEL, SEED, SMOKE, RECIPE_PATH, PROVISIONAL_FAMILY)
EVALUATE_LOCAL_TEST = not SMOKE
RUN_ROOT = OUTPUT_ROOT / f'{{TASK.upper()}}_{{FAMILY}}_{{MODEL}}_seed{{SEED}}_{{"smoke" if SMOKE else "full"}}'
print('SETTINGS:', TASK, FAMILY, MODEL, SEED, 'SMOKE' if SMOKE else 'LOCKED FULL')
'''), data, artifacts, train_helpers,
             cell('code', '''import tempfile
records, manifest, DATA_PROVENANCE = load_frozen_task(DATA_ROOT, TASK, Path(tempfile.gettempdir())/'week7_input', split_seed=42)
if manifest.get('protocol') == 'paired_seen_unseen':
    raise ValueError('Expected the primary frozen split, not an RQ2 diagnostic.')
if LOCKED_RECIPE is None:
    expected_total, expected_dev = {'nn': (3490, 504), 'pv': (1567, 231)}[TASK]
    if len(records) != expected_total or len(manifest['partitions']['dev']) != expected_dev:
        raise ValueError('Smoke preparation expects the user-selected current 504/231 Dataset.')
validate_recipe_manifest(LOCKED_RECIPE, TASK, manifest)
if RUN_ROOT.exists() and any(RUN_ROOT.iterdir()):
    raise ValueError('Preserve existing output; start a fresh Kaggle session/version, no automatic overwrite or resume.')
RUN_ROOT.mkdir(parents=True)
dump(RUN_ROOT/'data_provenance.json', DATA_PROVENANCE)
dump(RUN_ROOT/'RECIPE_RECORD.json', dict(smoke=SMOKE, recipe=LOCKED_RECIPE, manifest_sha256=manifest_digest(manifest)))
print('DATA_GATE_PASS:', TASK, {k: len(v) for k, v in manifest['partitions'].items()})
'''), cell('code', '''model, tokenizer, metadata = train(records, manifest, CONFIG, MODEL, RUN_ROOT,
                                   resume=None, evaluate_test=EVALUATE_LOCAL_TEST)
ARTIFACT_MANIFEST = publish_run_artifacts(RUN_ROOT, PUBLISH_ROOT, MODEL, TASK, SEED, smoke=SMOKE)
inventory = verify_published_artifacts(ARTIFACT_MANIFEST)
print('OUTPUTS_READY:', TASK, FAMILY, MODEL, SEED, 'smoke=', SMOKE)
print('Keep files:', [i['name'] for i in inventory['files']])
print('No seed/backbone selection using internal-test scores.')
'''), cell('markdown', '''Save Version with outputs; download model/results and ARTIFACTS.json from that version.
Keep best.pt, tokenizer, config and results for each full run; resume.pt is not needed for inference.
Record the saved-version URL, GPU, packages, runtime and recipe provenance. No raw data or weights in Git.
''')]
    save(f'{index:02d}_{task.upper()}_{model}_FINAL_week7.ipynb', cells, model)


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
SEED = 42
MODE = 'replay_dev'  # or unlabeled
MODEL_PATH = Path('')  # Full model/complete ZIP or checkpoint directory from Add Input.
MODEL_PREFIX = None  # Auto-detect one best.pt; specify a prefix for combined model archives.
RESULTS_PATH = Path('')  # The corresponding results ZIP (required for replay_dev).
INPUT_PATH = Path('')  # Feature-only TSV (required for unlabeled).
DATA_ROOT = Path('/kaggle/input/datasets/minhdat27/cosense-data')
OUTPUT_DIR = Path(f'/kaggle/working/week7_predict_{TASK}_{MODEL}_seed{SEED}')
ALLOW_SMOKE_CHECKPOINT = False  # True only for an explicitly labelled smoke replay.
EXPECTED_BACKBONE = None  # Set to the backbone chosen by the merged final recipe.
if not MODEL_PATH.is_file() and not (MODEL_PATH/'best.pt').is_file():
    raise ValueError('Fill MODEL_PATH with the actual checkpoint ZIP or directory.')
if MODE not in ('replay_dev', 'unlabeled'):
    raise ValueError('MODE must be replay_dev or unlabeled.')
if MODE == 'replay_dev' and not RESULTS_PATH.is_file():
    raise ValueError('Fill RESULTS_PATH with the matching dev results ZIP.')
if MODE == 'unlabeled' and not INPUT_PATH.is_file():
    raise ValueError('Fill INPUT_PATH with a feature-only TSV.')
'''), data, artifacts, train_helpers, cell('code', io_helpers),
             cell('code', (HERE / 'predict_replay.py').read_text(encoding='utf-8'))]
    save('05_PREDICT_REPLAY_week7.ipynb', cells, 'PREDICT')


if __name__ == '__main__':
    for i, (task, model) in enumerate([('nn', 'B1'), ('nn', 'B2'), ('pv', 'B1'), ('pv', 'B2')], 1):
        build_training(task, model, i)
    build_predict()
    print('Built four gated training templates and one PREDICT/replay notebook.')
