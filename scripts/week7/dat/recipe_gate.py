"""Shared offline recipe gate, embedded in the Week 7 notebooks."""
import hashlib
import json
from pathlib import Path
import re

BACKBONES = {
    'BERT': ('bert-base-uncased', '86b5e0934494bd15c9632b12f734a8a67f723594'),
    'RoBERTa': ('FacebookAI/roberta-base', 'e2da8e2f811d1448a5b465c236feacd80ffbac7b'),
    'DeBERTaV3': ('microsoft/deberta-v3-base', '8ccc9b6f36199bec6961081d44eb72fb3f7353f3'),
}
DEFAULT_PARAMS = dict(lr=2e-5, batch_size=8, accumulation=2, epochs=8, patience=2,
                      max_length=128, layer=-1, fallback='expression')


def manifest_digest(manifest):
    return hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def read_locked_recipe(path):
    path = Path(path)
    if not path.is_file():
        raise ValueError('Full Week 7 runs require recipe_final.json from the team-approved merged recipe; smoke is still available.')
    recipe = json.loads(path.read_text(encoding='utf-8-sig'))
    if recipe.get('status') != 'locked' or recipe.get('checkpoint_metric') != 'dev_spearman' or recipe.get('refit') is not False:
        raise ValueError('Recipe must be locked, select by dev Spearman, and use no refit.')
    if not re.fullmatch(r'[0-9a-f]{40}', recipe.get('source_commit', '')):
        raise ValueError('Record the actual commit of the approved merged recipe.')
    if set(recipe.get('approved_by', [])) != {'dat', 'phat', 'cuong', 'khang'}:
        raise ValueError('Record all four team approvals; do not fill approvals before they occur.')
    params = recipe.get('params', {})
    if set(params) != set(DEFAULT_PARAMS) or params != DEFAULT_PARAMS:
        raise ValueError('This preparation supports the current fixed recipe only; regenerate/review if the locked recipe changes.')
    for task in ('nn', 'pv'):
        item = recipe['tasks'][task]
        family = item.get('family')
        if family not in BACKBONES or (item.get('backbone'), item.get('revision')) != BACKBONES[family]:
            raise ValueError('Choose and pin the actual approved backbone for each task.')
        if not re.fullmatch(r'[0-9a-f]{64}', item.get('manifest_sha256', '')):
            raise ValueError('Missing frozen split identity.')
    return recipe


def resolve_settings(task, model, seed, smoke, recipe_path, provisional_family='BERT'):
    if task not in ('nn', 'pv') or model not in ('B1', 'B2') or seed not in (42, 43, 44):
        raise ValueError('Expected NN/PV, B1/B2, seed42/43/44.')
    recipe = None if smoke else read_locked_recipe(recipe_path)
    family = provisional_family if smoke else recipe['tasks'][task]['family']
    if family not in BACKBONES:
        raise ValueError('Unsupported backbone family.')
    backbone, revision = BACKBONES[family]
    config = dict(DEFAULT_PARAMS, backbone=backbone, revision=revision, seed=seed, smoke=smoke,
                  allow_cpu=False, log_every_batches=20)
    if smoke:
        config.update(epochs=1, smoke_rows=16)
    return family, config, recipe


def validate_recipe_manifest(recipe, task, manifest):
    if recipe is not None and manifest_digest(manifest) != recipe['tasks'][task]['manifest_sha256']:
        raise ValueError('Dataset split differs from the locked recipe; stop before training/test evaluation.')
