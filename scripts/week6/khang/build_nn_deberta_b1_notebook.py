"""Build notebooks/NN_DeBERTaV3_B1_seed42_kaggle.ipynb from NN_B1_kaggle.ipynb.

Same backbone/revision, dtype guards and `family` artifact naming as the
Week-5 DeBERTa B2 notebooks (scripts/week5/phat/build_deberta_notebooks.py).
No preprocessing gate: B1 reads only the expression, no alignment fallback.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BACKBONE = "microsoft/deberta-v3-base"
REVISION = "8ccc9b6f36199bec6961081d44eb72fb3f7353f3"

# (old, new): each must occur exactly once across all code cells.
PATCHES = [
    ("'scipy': ('1.13','2','scipy>=1.13,<2')}",
     "'scipy': ('1.13','2','scipy>=1.13,<2'),\n"
     "            'sentencepiece': ('0.2','1','sentencepiece>=0.2,<1')}"),
    ("return self.head(torch.cat(pooled,dim=-1))",
     "return self.head(torch.cat(pooled,dim=-1).to(self.head[1].weight.dtype))"),
    ("self.encoder=encoder if encoder is not None else AutoModel.from_pretrained(backbone,revision=revision)",
     "self.encoder=encoder if encoder is not None else AutoModel.from_pretrained(backbone,revision=revision)\n"
     "        self.encoder.float()"),
    ("result=np.concatenate(preds)\n    return result[inverse]",
     "result=np.concatenate(preds)\n"
     "    if not np.isfinite(result).all():\n"
     "        raise FloatingPointError(\n"
     "            f'Non-finite predictions: {int((~np.isfinite(result)).sum())}/'\n"
     "            f'{result.size}; check encoder parameter dtype and optimizer stability')\n"
     "    return result[inverse]"),
    ("def publish_run_artifacts(run_root, publish_root, model, task, seed, smoke=False):",
     "def publish_run_artifacts(run_root, publish_root, model, task, seed, smoke=False, family=None):"),
    ("    tag = f'{task.upper()}_{model}_seed{seed}_{\"smoke\" if smoke else \"full\"}'",
     "    family_tag = f'{family}_' if family else ''\n"
     "    tag = f'{task.upper()}_{family_tag}{model}_seed{seed}_{\"smoke\" if smoke else \"full\"}'"),
    ("publish_run_artifacts(RUN_ROOT, PUBLISH_ROOT, 'B1', TASK, SEED, smoke=SMOKE)",
     "publish_run_artifacts(RUN_ROOT, PUBLISH_ROOT, 'B1', TASK, SEED, smoke=SMOKE, family=NOTEBOOK_FAMILY)"),
    ("publish_run_artifacts(EXPORT_RUN_ROOT, PUBLISH_ROOT, 'B1', TASK, SEED, smoke=SMOKE)",
     "publish_run_artifacts(EXPORT_RUN_ROOT, PUBLISH_ROOT, 'B1', TASK, SEED, smoke=SMOKE, family=NOTEBOOK_FAMILY)"),
    ("tag = f'{TASK.upper()}_B1_seed{SEED}_{\"smoke\" if SMOKE else \"full\"}'",
     "tag = f'{TASK.upper()}_{NOTEBOOK_FAMILY}_B1_seed{SEED}_{\"smoke\" if SMOKE else \"full\"}'"),
    ("expected_run = OUTPUT_ROOT / f'{TASK.upper()}_B1_seed{SEED}",
     "expected_run = OUTPUT_ROOT / f'{TASK.upper()}_DeBERTaV3_B1_seed{SEED}"),
]

CONFIG_CELL = f"""NOTEBOOK_FAMILY = 'DeBERTaV3'
NOTEBOOK_MODEL = 'B1'
MODEL = 'B1'
TASK = 'nn'
SEED = 42
SPLIT_SEED = 42
SMOKE = True  # Đổi False cho run full sau khi smoke PASS.
DATA_ROOT = Path(os.environ.get('DATA_ROOT', '/kaggle/input'))
OUTPUT_ROOT = Path(os.environ.get('OUTPUT_ROOT', '/kaggle/working/cosense_outputs'))
KAGGLE_SESSION = Path('/kaggle/input').is_dir()
PUBLISH_ROOT = Path('/kaggle/working') if KAGGLE_SESSION else OUTPUT_ROOT
if KAGGLE_SESSION and not OUTPUT_ROOT.resolve().is_relative_to(PUBLISH_ROOT.resolve()):
    raise ValueError('OUTPUT_ROOT phải nằm dưới /kaggle/working để Kaggle lưu file outputs.')
RESUME = None
EVALUATE_LOCAL_TEST = False  # Chỉ 12 run cuối mới đặt True (plan/recipe_final.md).
CONFIG = dict(backbone='{BACKBONE}', revision='{REVISION}',
              seed=SEED, lr=2e-5, batch_size=8, accumulation=2, epochs=8, patience=2,
              max_length=128, layer=-1, smoke=SMOKE, allow_cpu=False, fallback='expression', log_every_batches=20)
if SMOKE: CONFIG.update(epochs=1, smoke_rows=16)
if TASK != 'nn' or MODEL != NOTEBOOK_MODEL or SEED not in (42, 43, 44) or SPLIT_SEED != 42:
    raise ValueError('Sai identity của notebook NN DeBERTa-v3 B1.')
RUN_ROOT = OUTPUT_ROOT / f'{{TASK.upper()}}_DeBERTaV3_B1_seed{{SEED}}_{{"smoke" if SMOKE else "full"}}'
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
print('CONFIRMED:', TASK, NOTEBOOK_FAMILY, MODEL, 'SMOKE' if SMOKE else 'FULL', 'seed', SEED)
print('Backbone:', CONFIG['backbone'], '@', CONFIG['revision'])
print('Data:', DATA_ROOT, '| Run:', RUN_ROOT)
"""

INTRO = (
    "# CoSense NN DeBERTa-v3 B1 — seed 42\n\n"
    "Như `NN_B1_kaggle.ipynb` nhưng backbone là `microsoft/deberta-v3-base` (revision ghim trong cell cấu hình). "
    "Giữ frozen split, head, loss, optimizer, batch, epoch budget và checkpoint rule giống B2 DeBERTa. "
    "Mặc định chạy **smoke** (16 dòng, 1 epoch); đổi `SMOKE=False` cho run full. "
    "Cần GPU + Internet. Internal test khóa (`EVALUATE_LOCAL_TEST=False`) trừ 12 run cuối.\n"
)


def lines(text):
    return text.splitlines(keepends=True)


def build():
    nb = json.loads((ROOT / "notebooks/NN_B1_kaggle.ipynb").read_text(encoding="utf-8"))
    cells = nb["cells"]
    for old, new in PATCHES:
        hits = [c for c in cells if c["cell_type"] == "code" and old in "".join(c["source"])]
        if len(hits) != 1 or "".join(hits[0]["source"]).count(old) != 1:
            raise RuntimeError(f"Patch target changed or ambiguous: {old[:60]!r}")
        hits[0]["source"] = lines("".join(hits[0]["source"]).replace(old, new))
    cells[0]["source"] = lines(INTRO)
    cells[4]["source"] = lines(CONFIG_CELL)
    nb["metadata"]["cosense"] = {
        "standalone": True, "model": "B1", "task": "nn",
        "backbone_family": "DeBERTaV3", "backbone": BACKBONE, "revision": REVISION,
        "training_seed": 42, "split_seed": 42, "internal_test": False,
        "default_mode": "smoke",
    }
    return nb


if __name__ == "__main__":
    target = ROOT / "notebooks/NN_DeBERTaV3_B1_seed42_kaggle.ipynb"
    target.write_text(json.dumps(build(), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(target.relative_to(ROOT))
