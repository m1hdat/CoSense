"""Build the standalone PV RoBERTa B1/B2 seed-42 Kaggle notebook."""

from __future__ import annotations

import copy
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "notebooks/PV_B2_kaggle.ipynb"
TARGET = ROOT / "notebooks/PV_RoBERTa_B1_B2_seed42_kaggle.ipynb"


def markdown(source: str, cell_id: str) -> dict:
    return {
        "cell_type": "markdown",
        "id": cell_id,
        "metadata": {},
        "source": source.splitlines(keepends=True),
    }


def code(source: str, cell_id: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": cell_id,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


def source_text(cell: dict) -> str:
    return "".join(cell["source"])


def build() -> dict:
    base = json.loads(SOURCE.read_text(encoding="utf-8"))
    shared = [copy.deepcopy(base["cells"][index]) for index in (6, 7, 8)]
    for index, cell in enumerate(shared, start=1):
        cell["id"] = f"roberta-shared-{index}"
        cell["execution_count"] = None
        cell["outputs"] = []

    # Keep the standalone artifact exporter, but make the family visible in filenames.
    exporter = source_text(shared[1])
    old_signature = "def publish_run_artifacts(run_root, publish_root, model, task, seed, smoke=False):"
    new_signature = (
        "def publish_run_artifacts(run_root, publish_root, model, task, seed, "
        "smoke=False, family=None):"
    )
    old_tag = "    tag = f'{task.upper()}_{model}_seed{seed}_{\"smoke\" if smoke else \"full\"}'"
    new_tag = (
        "    family_tag = f'{family}_' if family else ''\n"
        "    tag = f'{task.upper()}_{family_tag}{model}_seed{seed}_{\"smoke\" if smoke else \"full\"}'"
    )
    if exporter.count(old_signature) != 1 or exporter.count(old_tag) != 1:
        raise RuntimeError("Base notebook exporter contract changed; review the RoBERTa builder")
    exporter = exporter.replace(old_signature, new_signature).replace(old_tag, new_tag)
    shared[1]["source"] = exporter.splitlines(keepends=True)

    intro = """# CoSense PV RoBERTa — B1/B2 seed 42

Notebook độc lập cho pilot đổi **duy nhất backbone/tokenizer** từ BERT sang
`FacebookAI/roberta-base`. B1 và B2 được khởi tạo mới và chạy tuần tự với cùng
frozen PV split, seed, head, loss, optimizer, batch, epoch budget và checkpoint rule.

Quy tắc an toàn:

- chạy preprocessing gate trên toàn bộ 1.557 rows trước GPU training;
- fallback counts phải giữ đúng mốc BERT 174/32/25 cho train/dev/test và không truncation;
- không dùng internal test (`EVALUATE_LOCAL_TEST=False`);
- không trộn H1/H2/H3 vào pilot này;
- seed 43/44 chỉ được mở khi B2 seed 42 được phân loại `better` hoặc `inconclusive`
  so với BERT B2 seed 42 trên cùng frozen dev 236 rows.
"""

    config = """NOTEBOOK_FAMILY = 'RoBERTa'
MODELS = ('B1', 'B2')
TASK = 'pv'
SEED = 42
SPLIT_SEED = 42
SMOKE = False
DATA_ROOT = Path(os.environ.get('DATA_ROOT', '/kaggle/input'))
OUTPUT_ROOT = Path(os.environ.get('OUTPUT_ROOT', '/kaggle/working/cosense_roberta_outputs'))
KAGGLE_SESSION = Path('/kaggle/input').is_dir()
PUBLISH_ROOT = Path('/kaggle/working') if KAGGLE_SESSION else OUTPUT_ROOT
if KAGGLE_SESSION and not OUTPUT_ROOT.resolve().is_relative_to(PUBLISH_ROOT.resolve()):
    raise ValueError('OUTPUT_ROOT phải nằm dưới /kaggle/working để Kaggle lưu outputs.')
EVALUATE_LOCAL_TEST = False
RESUME = {'B1': None, 'B2': None}
CONFIG = dict(
    backbone='FacebookAI/roberta-base',
    revision='e2da8e2f811d1448a5b465c236feacd80ffbac7b',
    seed=SEED, lr=2e-5, batch_size=8, accumulation=2, epochs=8, patience=2,
    max_length=128, layer=-1, smoke=SMOKE, allow_cpu=False,
    fallback='expression', log_every_batches=20,
)
if SMOKE:
    CONFIG.update(epochs=1, smoke_rows=16)
if TASK != 'pv' or SEED != 42 or SPLIT_SEED != 42:
    raise ValueError('Notebook này chỉ dành cho PV seed 42 trên frozen split seed 42.')
RUN_ROOTS = {
    variant: OUTPUT_ROOT / f'PV_RoBERTa_{variant}_seed{SEED}_{"smoke" if SMOKE else "full"}'
    for variant in MODELS
}
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
print('CONFIRMED:', TASK, NOTEBOOK_FAMILY, MODELS, 'seed', SEED)
print('Backbone:', CONFIG['backbone'], '@', CONFIG['revision'])
print('Runs:', {key: str(value) for key, value in RUN_ROOTS.items()})
"""

    load_data = """import tempfile
records, manifest, DATA_PROVENANCE = load_frozen_task(
    DATA_ROOT, TASK, Path(tempfile.gettempdir())/'cosense_input_cache', split_seed=SPLIT_SEED)
print(json.dumps(DATA_PROVENANCE, indent=2))
print('Alignment:', dict(__import__('collections').Counter(r['alignment_status'] for r in records)))
for run_root in RUN_ROOTS.values():
    run_root.mkdir(parents=True, exist_ok=True)
    dump(run_root/'data_provenance.json', DATA_PROVENANCE)
"""

    gate = """from collections import Counter, defaultdict
from transformers import AutoTokenizer

gate_tokenizer = AutoTokenizer.from_pretrained(
    CONFIG['backbone'], revision=CONFIG['revision'], use_fast=True)
if not gate_tokenizer.is_fast:
    raise RuntimeError('RoBERTa preprocessing gate requires a fast tokenizer.')

split_by_id = {
    context_id: split
    for split, context_ids in manifest['partitions'].items()
    for context_id in context_ids
}
expected_rows = {'train': 1093, 'dev': 236, 'test': 228}
expected_b2_fallback = {'train': 174, 'dev': 32, 'test': 25}
observed = {
    variant: {split: dict(rows=0, fallback=0, truncated=0, reasons=Counter())
              for split in ('train', 'dev', 'test')}
    for variant in MODELS
}

for variant in MODELS:
    for record in records:
        split = split_by_id[record['context_id']]
        encoded = encode(record, gate_tokenizer, variant, CONFIG['max_length'], CONFIG['fallback'])
        if sum(encoded['part1_mask']) == 0 or sum(encoded['part2_mask']) == 0:
            raise RuntimeError(f'Empty constituent mask: {variant} {record["context_id"]}')
        stats = observed[variant][split]
        stats['rows'] += 1
        stats['fallback'] += int(encoded['fallback_reason'] is not None)
        stats['truncated'] += int(encoded['truncated'])
        stats['reasons'][encoded['fallback_reason'] or 'none'] += 1

serializable = {}
for variant in MODELS:
    serializable[variant] = {}
    for split in ('train', 'dev', 'test'):
        stats = observed[variant][split]
        serializable[variant][split] = {
            'rows': stats['rows'], 'fallback': stats['fallback'],
            'truncated': stats['truncated'], 'reasons': dict(stats['reasons'])}
        if stats['rows'] != expected_rows[split]:
            raise RuntimeError(f'Row-count gate failed: {variant} {split} {stats}')
        if stats['truncated'] != 0:
            raise RuntimeError(f'Truncation gate failed: {variant} {split} {stats}')
        expected_fallback = 0 if variant == 'B1' else expected_b2_fallback[split]
        if stats['fallback'] != expected_fallback:
            raise RuntimeError(
                f'Fallback gate failed: {variant} {split}; '
                f'expected {expected_fallback}, observed {stats["fallback"]}')

PREPROCESSING_GATE = {
    'status': 'PASS', 'task': TASK, 'seed': SEED, 'split_seed': SPLIT_SEED,
    'backbone': CONFIG['backbone'], 'revision': CONFIG['revision'],
    'max_length': CONFIG['max_length'], 'expected_b2_fallback': expected_b2_fallback,
    'observed': serializable,
}
GATE_PATH = PUBLISH_ROOT/'PV_RoBERTa_seed42_preprocessing_gate.json'
dump(GATE_PATH, PREPROCESSING_GATE)
print(json.dumps(PREPROCESSING_GATE, indent=2))
print('PREPROCESSING_GATE_PASS:', GATE_PATH)
"""

    train_cell = """if PREPROCESSING_GATE.get('status') != 'PASS':
    raise RuntimeError('Preprocessing gate must pass before training.')
if EVALUATE_LOCAL_TEST:
    raise RuntimeError('Internal test must remain closed during recipe selection.')

ARTIFACT_MANIFESTS = {}
for variant in MODELS:
    run_root = RUN_ROOTS[variant]
    print(f'\\nTRAIN: PV RoBERTa {variant} seed {SEED}', flush=True)
    model, tokenizer, metadata = train(
        records, manifest, CONFIG, variant, run_root,
        resume=RESUME[variant], evaluate_test=False)
    print(variant, 'finished; best training epoch:', metadata['best_epoch'] + 1)
    ARTIFACT_MANIFESTS[variant] = publish_run_artifacts(
        run_root, PUBLISH_ROOT, variant, TASK, SEED, smoke=SMOKE, family=NOTEBOOK_FAMILY)
    del model, tokenizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
"""

    metrics = """import pandas as pd

BERT_REFERENCE = {
    'B1': {'spearman': 0.223882, 'rmse': 1.092943, 'delta_mae': 0.901047},
    'B2': {'spearman': 0.534020, 'rmse': 0.938626, 'delta_mae': 0.842288},
}
frames, result_rows, decisions = {}, [], {}
for variant in MODELS:
    metadata, run_metrics, frame = read_bundle(RUN_ROOTS[variant]/'dev/results_bundle.zip')
    if (metadata['model'], metadata['task'], metadata['seed']) != (variant, TASK, SEED):
        raise RuntimeError(f'Wrong result identity for {variant}')
    if metadata['config']['backbone'] != CONFIG['backbone']:
        raise RuntimeError(f'Wrong backbone in {variant} result metadata')
    if len(frame) != 236:
        raise RuntimeError(f'Expected 236 frozen dev predictions for {variant}')
    frames[variant] = frame
    values = run_metrics['outputs']['Avg']
    current = {
        'spearman': values['spearman']['value'],
        'rmse': values['rmse'],
        'delta_mae': values['delta_mae_macro'],
    }
    reference = BERT_REFERENCE[variant]
    delta_spearman = current['spearman'] - reference['spearman']
    rmse_gain = reference['rmse'] - current['rmse']
    if delta_spearman > 0 and rmse_gain >= 0:
        classification = 'better'
    elif delta_spearman < 0 and rmse_gain < 0:
        classification = 'worse'
    else:
        classification = 'inconclusive'
    decisions[variant] = {
        'classification': classification,
        'delta_spearman_vs_bert': delta_spearman,
        'rmse_gain_vs_bert': rmse_gain,
        'delta_mae_gain_vs_bert': reference['delta_mae'] - current['delta_mae'],
    }
    result_rows.append({'model': variant, **current, **decisions[variant]})

if set(frames['B1']['context_id']) != set(frames['B2']['context_id']):
    raise RuntimeError('B1/B2 dev prediction IDs differ')
paired_summary, _paired_frame = compare_predictions(
    frames['B1'], frames['B2'], TASK, replicates=1000, seed=SEED
)
SEED_EXTENSION_GATE = decisions['B2']['classification'] in {'better', 'inconclusive'}
SUMMARY = {
    'task': TASK, 'backbone': CONFIG['backbone'], 'revision': CONFIG['revision'],
    'seed': SEED, 'bert_reference': BERT_REFERENCE, 'decisions': decisions,
    'seed_43_44_allowed': SEED_EXTENSION_GATE, 'paired_b2_minus_b1': paired_summary,
}
summary_path = PUBLISH_ROOT/'PV_RoBERTa_seed42_decision.json'
dump(summary_path, SUMMARY)
display(pd.DataFrame(result_rows))
print(json.dumps(SUMMARY, indent=2))
print('DECISION:', 'seed 43/44 allowed' if SEED_EXTENSION_GATE else 'STOP after seed 42')
print('Decision artifact:', summary_path)
"""

    final_notes = """## Save Version và tải outputs

Sau khi `Save & Run All` hoàn tất, tab Output phải có:

- `PV_RoBERTa_seed42_preprocessing_gate.json`;
- ba artifact cho B1 và ba artifact cho B2 với prefix `PV_RoBERTa_*`;
- `PV_RoBERTa_seed42_decision.json`.

Không chạy seed 43/44 trong notebook này. Chỉ tạo notebook multi-seed riêng sau khi đọc
`seed_43_44_allowed` và kiểm tra thủ công identity/config/artifact của cả hai run.
"""

    cells = [
        markdown(intro, "roberta-intro"),
        copy.deepcopy(base["cells"][1]),
        copy.deepcopy(base["cells"][2]),
        markdown("## 2. Cấu hình khóa\n", "roberta-config-title"),
        code(config, "roberta-config"),
        markdown("## 3. Code dùng chung — nhúng trong notebook\n", "roberta-shared-title"),
        *shared,
        markdown("## 4. Đọc frozen PV bundle\n", "roberta-data-title"),
        code(load_data, "roberta-data"),
        markdown("## 5. Preprocessing gate — phải PASS trước train\n", "roberta-gate-title"),
        code(gate, "roberta-gate"),
        markdown("## 6. Train B1 rồi B2 — hai khởi tạo độc lập\n", "roberta-train-title"),
        code(train_cell, "roberta-train"),
        markdown("## 7. Metrics và decision gate cho seed 43/44\n", "roberta-metrics-title"),
        code(metrics, "roberta-metrics"),
        markdown(final_notes, "roberta-save"),
    ]
    for cell in cells:
        if cell["cell_type"] == "code":
            cell["execution_count"] = None
            cell["outputs"] = []
    cells[1]["id"] = "roberta-env-title"
    cells[2]["id"] = "roberta-env"

    metadata = copy.deepcopy(base["metadata"])
    metadata["cosense"] = {
        "standalone": True,
        "model": "B1+B2",
        "backbone_family": "RoBERTa",
        "backbone": "FacebookAI/roberta-base",
        "backbone_revision": "e2da8e2f811d1448a5b465c236feacd80ffbac7b",
        "default_task": "pv",
        "training_seed": 42,
        "split_seed": 42,
        "frozen_splits": True,
        "preprocessing_gate": True,
        "internal_test": False,
        "generated_by": "scripts/build_pv_roberta_notebook.py",
    }
    return {"cells": cells, "metadata": metadata, "nbformat": 4, "nbformat_minor": 5}


def main() -> None:
    notebook = build()
    TARGET.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"Wrote {TARGET.relative_to(ROOT)} with {len(notebook['cells'])} cells")


if __name__ == "__main__":
    main()
