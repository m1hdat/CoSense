"""Build standalone Week-5 DeBERTa-v3 B2 notebooks for NN and PV."""

from __future__ import annotations

import copy
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
BACKBONE = "microsoft/deberta-v3-base"
REVISION = "8ccc9b6f36199bec6961081d44eb72fb3f7353f3"


def source_text(cell: dict) -> str:
    return "".join(cell["source"])


def code(source: str, cell_id: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": cell_id,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


def markdown(source: str, cell_id: str) -> dict:
    return {
        "cell_type": "markdown",
        "id": cell_id,
        "metadata": {},
        "source": source.splitlines(keepends=True),
    }


def build(task: str) -> dict:
    upper = task.upper()
    source_path = ROOT / f"notebooks/{upper}_B2_kaggle.ipynb"
    notebook = json.loads(source_path.read_text(encoding="utf-8"))
    cells = copy.deepcopy(notebook["cells"])

    # The pinned DeBERTa checkpoint can emit FP16 hidden states on Kaggle GPU
    # while the freshly initialized regression head remains FP32. Training is
    # protected by autocast, but the shared evaluation path is not. Normalize
    # the pooled representation to the head dtype before every forward pass so
    # smoke/full evaluation and offline checkpoint inference share one contract.
    old_forward = "return self.head(torch.cat(pooled,dim=-1))"
    new_forward = (
        "return self.head(torch.cat(pooled,dim=-1).to(self.head[1].weight.dtype))"
    )
    forward_replacements = 0
    for cell in cells:
        if cell["cell_type"] != "code":
            continue
        text = source_text(cell)
        if old_forward in text:
            forward_replacements += text.count(old_forward)
            cell["source"] = text.replace(old_forward, new_forward).splitlines(
                keepends=True
            )
    if forward_replacements != 1:
        raise RuntimeError("Regressor forward contract changed; review dtype guard")

    # DeBERTa-v3-base currently resolves to FP16 checkpoint tensors in the
    # Kaggle/Transformers runtime. AdamW must update FP32 master weights; if the
    # encoder stays FP16, the first optimizer step can turn all dev predictions
    # into NaN even though the two pre-step smoke losses are finite.
    old_encoder = (
        "self.encoder=encoder if encoder is not None else "
        "AutoModel.from_pretrained(backbone,revision=revision)"
    )
    new_encoder = old_encoder + "\n        self.encoder.float()"
    encoder_replacements = 0
    old_predict_tail = "result=np.concatenate(preds)\n    return result[inverse] if inverse is not None else result"
    new_predict_tail = (
        "result=np.concatenate(preds)\n"
        "    if not np.isfinite(result).all():\n"
        "        raise FloatingPointError(\n"
        "            f'Non-finite predictions: {int((~np.isfinite(result)).sum())}/'\n"
        "            f'{result.size}; check encoder parameter dtype and optimizer stability')\n"
        "    return result[inverse] if inverse is not None else result"
    )
    predict_replacements = 0
    for cell in cells:
        if cell["cell_type"] != "code":
            continue
        text = source_text(cell)
        if old_encoder in text:
            encoder_replacements += text.count(old_encoder)
            text = text.replace(old_encoder, new_encoder)
        if old_predict_tail in text:
            predict_replacements += text.count(old_predict_tail)
            text = text.replace(old_predict_tail, new_predict_tail)
        cell["source"] = text.splitlines(keepends=True)
    if encoder_replacements != 1 or predict_replacements != 1:
        raise RuntimeError("Training dtype contract changed; review FP32 master-weight guard")

    cells[0]["source"] = (
        f"# CoSense {upper} DeBERTa-v3 B2 — seed 42\n\n"
        "Tuần 5: thay duy nhất backbone/tokenizer của BERT B2 bằng "
        "`microsoft/deberta-v3-base`; giữ frozen split, head, loss, optimizer, "
        "batch, epoch budget và checkpoint rule. Notebook mặc định chạy smoke. "
        "Chỉ đổi `SMOKE=False` sau khi preprocessing gate và smoke run PASS.\n\n"
        "Internal test luôn khóa trong giai đoạn chọn recipe.\n"
    ).splitlines(keepends=True)

    setup = source_text(cells[2])
    old_required = "'scipy': ('1.13','2','scipy>=1.13,<2')}"
    new_required = (
        "'scipy': ('1.13','2','scipy>=1.13,<2'),\n"
        "            'sentencepiece': ('0.2','1','sentencepiece>=0.2,<1')}"
    )
    if setup.count(old_required) != 1:
        raise RuntimeError("Dependency cell changed; review the DeBERTa builder")
    cells[2]["source"] = setup.replace(old_required, new_required).splitlines(keepends=True)

    config = f"""NOTEBOOK_FAMILY = 'DeBERTaV3'
NOTEBOOK_MODEL = 'B2'
MODEL = 'B2'
TASK = '{task}'
SEED = 42
SPLIT_SEED = 42
SMOKE = True
DATA_ROOT = Path(os.environ.get('DATA_ROOT', '/kaggle/input'))
OUTPUT_ROOT = Path(os.environ.get('OUTPUT_ROOT', '/kaggle/working/cosense_deberta_outputs'))
KAGGLE_SESSION = Path('/kaggle/input').is_dir()
PUBLISH_ROOT = Path('/kaggle/working') if KAGGLE_SESSION else OUTPUT_ROOT
if KAGGLE_SESSION and not OUTPUT_ROOT.resolve().is_relative_to(PUBLISH_ROOT.resolve()):
    raise ValueError('OUTPUT_ROOT phải nằm dưới /kaggle/working để Kaggle lưu outputs.')
RESUME = None
EVALUATE_LOCAL_TEST = False
CONFIG = dict(
    backbone='{BACKBONE}', revision='{REVISION}',
    seed=SEED, lr=2e-5, batch_size=8, accumulation=2, epochs=8, patience=2,
    max_length=128, layer=-1, smoke=SMOKE, allow_cpu=False,
    fallback='expression', log_every_batches=20,
)
if SMOKE:
    CONFIG.update(epochs=1, smoke_rows=16)
if TASK != '{task}' or MODEL != 'B2' or SEED != 42 or SPLIT_SEED != 42:
    raise ValueError('Sai identity của notebook Week-5 DeBERTa-v3.')
if EVALUATE_LOCAL_TEST:
    raise RuntimeError('Internal test phải đóng trong recipe selection.')
RUN_ROOT = OUTPUT_ROOT / f'{{TASK.upper()}}_DeBERTaV3_B2_seed{{SEED}}_{{"smoke" if SMOKE else "full"}}'
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
print('CONFIRMED:', TASK, NOTEBOOK_FAMILY, MODEL, 'SMOKE' if SMOKE else 'FULL', 'seed', SEED)
print('Backbone:', CONFIG['backbone'], '@', CONFIG['revision'])
print('Data:', DATA_ROOT, '| Run:', RUN_ROOT)
"""
    cells[4]["source"] = config.splitlines(keepends=True)

    exporter = source_text(cells[7])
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
        raise RuntimeError("Exporter contract changed; review the DeBERTa builder")
    exporter = exporter.replace(old_signature, new_signature).replace(old_tag, new_tag)
    cells[7]["source"] = exporter.splitlines(keepends=True)

    gate_intro = markdown(
        "## Preprocessing gate\n\n"
        "Tokenize **chỉ train/dev** trước training; ghi số fallback/truncation và fail "
        "nếu tokenizer không fast, thiếu row hoặc constituent mask rỗng.\n",
        f"deberta-{task}-gate-intro",
    )
    gate = code(
        f"""from collections import Counter
from transformers import AutoTokenizer

if EVALUATE_LOCAL_TEST:
    raise RuntimeError('Internal test phải đóng trước preprocessing gate.')
gate_tokenizer = AutoTokenizer.from_pretrained(
    CONFIG['backbone'], revision=CONFIG['revision'], use_fast=True)
if not gate_tokenizer.is_fast:
    raise RuntimeError('DeBERTa-v3 preprocessing gate yêu cầu fast tokenizer.')

records_by_id = {{record['context_id']: record for record in records}}
observed = {{}}
for split in ('train', 'dev'):
    ids = manifest['partitions'][split]
    subset = [records_by_id[context_id] for context_id in ids]
    if len(subset) != len(ids):
        raise RuntimeError(f'Missing {{split}} rows before tokenization.')
    dataset = EncodedDataset(subset, gate_tokenizer, CONFIG, 'B2')
    empty_masks = 0
    for item in dataset.items:
        empty_masks += int(item['part1_mask'].sum().item() == 0)
        empty_masks += int(item['part2_mask'].sum().item() == 0)
    reasons = Counter(log['fallback_reason'] or 'none' for log in dataset.logs)
    observed[split] = {{
        'rows': len(dataset),
        'fallback': sum(log['fallback_reason'] is not None for log in dataset.logs),
        'truncated': sum(log['truncated'] for log in dataset.logs),
        'empty_constituent_masks': empty_masks,
        'fallback_reasons': dict(reasons),
    }}
    if len(dataset) != len(ids) or empty_masks:
        raise RuntimeError(f'Preprocessing gate failed for {{split}}: {{observed[split]}}')

PREPROCESSING_GATE = {{
    'status': 'PASS', 'task': TASK, 'model': MODEL, 'family': NOTEBOOK_FAMILY,
    'seed': SEED, 'split_seed': SPLIT_SEED, 'backbone': CONFIG['backbone'],
    'revision': CONFIG['revision'], 'max_length': CONFIG['max_length'],
    'internal_test_evaluated': False, 'observed': observed,
}}
GATE_PATH = PUBLISH_ROOT/'{upper}_DeBERTaV3_seed42_preprocessing_gate.json'
dump(GATE_PATH, PREPROCESSING_GATE)
print(json.dumps(PREPROCESSING_GATE, indent=2))
print('PREPROCESSING_GATE_PASS:', GATE_PATH)
""",
        f"deberta-{task}-gate",
    )

    train_source = f"""if PREPROCESSING_GATE.get('status') != 'PASS':
    raise RuntimeError('Preprocessing gate must pass before training.')
if EVALUATE_LOCAL_TEST:
    raise RuntimeError('Internal test must remain closed during recipe selection.')
if MODEL != 'B2' or CONFIG['seed'] != SEED or CONFIG['smoke'] != SMOKE:
    raise RuntimeError('Runtime settings không khớp notebook DeBERTa-v3 B2.')
expected_run = OUTPUT_ROOT / f'{{TASK.upper()}}_DeBERTaV3_B2_seed{{SEED}}_{{"smoke" if SMOKE else "full"}}'
if RUN_ROOT != expected_run:
    raise RuntimeError('Run path không khớp settings.')
print('TRAIN:', TASK, NOTEBOOK_FAMILY, MODEL, 'SMOKE' if SMOKE else 'FULL', 'seed', SEED, flush=True)
model, tokenizer, metadata = train(
    records, manifest, CONFIG, 'B2', RUN_ROOT,
    resume=RESUME, evaluate_test=False)
print('Training finished. Best epoch:', metadata['best_epoch'] + 1)
ARTIFACT_MANIFEST = publish_run_artifacts(
    RUN_ROOT, PUBLISH_ROOT, 'B2', TASK, SEED, smoke=SMOKE, family=NOTEBOOK_FAMILY)
"""
    cells[12]["source"] = train_source.splitlines(keepends=True)

    # Keep the recovery/export cell family-safe as well.
    for cell in cells:
        if cell["cell_type"] != "code":
            continue
        text = source_text(cell)
        text = text.replace(
            "publish_run_artifacts(EXPORT_RUN_ROOT, PUBLISH_ROOT, 'B2', TASK, SEED, smoke=SMOKE)",
            "publish_run_artifacts(EXPORT_RUN_ROOT, PUBLISH_ROOT, 'B2', TASK, SEED, smoke=SMOKE, family=NOTEBOOK_FAMILY)",
        )
        cell["source"] = text.splitlines(keepends=True)

    cells[11:11] = [gate_intro, gate]
    notebook["cells"] = cells
    notebook["metadata"]["cosense"] = {
        "standalone": True,
        "model": "B2",
        "task": task,
        "backbone_family": "DeBERTaV3",
        "backbone": BACKBONE,
        "revision": REVISION,
        "training_seed": 42,
        "split_seed": 42,
        "preprocessing_gate": True,
        "internal_test": False,
        "default_mode": "smoke",
        "experiment_stage": "pilot",
    }
    return notebook


def main() -> None:
    for task in ("nn", "pv"):
        target = ROOT / f"notebooks/{task.upper()}_DeBERTaV3_B2_seed42_kaggle.ipynb"
        target.write_text(
            json.dumps(build(task), ensure_ascii=False, indent=1) + "\n",
            encoding="utf-8",
        )
        print(target.relative_to(ROOT))


if __name__ == "__main__":
    main()
