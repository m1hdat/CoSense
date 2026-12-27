"""Prepare Cuong's four final-run notebooks without editing shared notebooks."""
import argparse
import ast
import copy
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def build(output=HERE):
    output.mkdir(parents=True, exist_ok=True)
    policy = json.loads((HERE/'protocol.json').read_text(encoding='utf-8'))
    if digest(ROOT/'plan/recipe_final.md') != policy['recipe_sha256']:
        raise ValueError('Recipe changed: review protocol before rebuilding notebooks')
    deliveries = []
    for task, model, source in [
        ('pv', 'B2', 'PV_B2_kaggle.ipynb'),
        ('nn', 'B1', 'NN_DeBERTaV3_B1_seed42_kaggle.ipynb'),
    ]:
        source_path = ROOT/'notebooks'/source
        original = json.loads(source_path.read_text(encoding='utf-8'))
        for seed in [42, 43]:
            nb = copy.deepcopy(original)
            family = policy['chosen_backbones'][task]
            tag = f'{task.upper()}_{family}_{model}_seed{seed}_week8'
            config = ''.join(nb['cells'][4]['source'])
            config = config.replace('SEED = 42\n', f'SEED = {seed}\n', 1)
            # B1 source has an additional seed-42 identity guard.
            config = config.replace('or SEED != 42 or', f'or SEED != {seed} or')
            config = config.replace('SMOKE = True', 'SMOKE = False')
            config = config.replace('EVALUATE_LOCAL_TEST = False', 'EVALUATE_LOCAL_TEST = True')
            config = config.replace('# Đổi False cho run full sau khi smoke PASS.', '# Final run tuần 8, không smoke.')
            config = re.sub(r'^RESUME = None[^\n]*', 'RESUME = None  # Tuần 8: chạy mới theo recipe đã duyệt.',
                            config, flags=re.MULTILINE)
            expected_config = dict(policy['fixed_config'], seed=seed,
                                   backbone=policy['backbones'][family]['name'],
                                   revision=policy['backbones'][family]['revision'])
            config += f'''\n# Frozen week-8 recipe; no refit and no test-based selection.
WEEK8_RUN = {tag!r}
WEEK8_RECIPE_SHA256 = {policy['recipe_sha256']!r}
WEEK8_MANIFEST_SHA256 = {policy['reference_manifests'][task]!r}
WEEK8_PARTITIONS = {policy['partitions'][task]!r}
if SMOKE or not EVALUATE_LOCAL_TEST or RESUME is not None:
    raise ValueError('Week 8 requires a fresh full run and internal-test export')
if (TASK, MODEL, SEED, SPLIT_SEED) != {(task, model, seed, 42)!r} or CONFIG != {expected_config!r}:
    raise ValueError('Run identity or training config differs from frozen week-8 recipe')
'''
            if task == 'nn':
                evidence = json.loads((HERE/'artifacts.json').read_text(encoding='utf-8'))['nn_b1_validation']
                for index in [6, 7, 8]:
                    payload = ''.join(original['cells'][index]['source']).encode('utf-8')
                    if hashlib.sha256(payload).hexdigest() != evidence['core_cells_sha256'][str(index)]:
                        raise ValueError('NN core changed: recheck full-seed44 validation basis before rebuilding')
                config += ('\n# Separate smoke omitted: matching full seed44 core already audited.\n'
                           '# No claim that a new Khang repo smoke passed.\n'
                           f'NN_B1_VALIDATION_EVIDENCE = {evidence!r}\n')
            nb['cells'][4]['source'] = config.splitlines(keepends=True)
            data_cell = ''.join(nb['cells'][10]['source'])
            data_cell += '''\n# Compare manifest content, allowing harmless JSON whitespace differences.
import hashlib
_manifest_identity = hashlib.sha256(json.dumps(manifest, sort_keys=True,
    ensure_ascii=False, separators=(',', ':')).encode('utf-8')).hexdigest()
if (_manifest_identity != WEEK8_MANIFEST_SHA256
        or DATA_PROVENANCE['split_rows'] != WEEK8_PARTITIONS):
    raise ValueError('Week 8 requires the frozen Dat NN504/PV231 bundle')
'''
            nb['cells'][10]['source'] = data_cell.splitlines(keepends=True)
            nb['cells'][0]['source'] = [
                f'# Tuần 8 — Cương: {task.upper()} {family} {model}, seed {seed}\n',
                '\nFull run theo `plan/recipe_final.md`: `SMOKE=False`, `EVALUATE_LOCAL_TEST=True`.\n',
                'Dataset: `minhdat27/cosense-data`, split cố định NN504/PV231 dev.\n',
                'NN B1: chờ Khang smoke đúng bản repo PASS, rồi điền saved-version URL ở cell cấu hình.\n',
                'Save & Run All trên GPU + Internet. Giữ `best.pt`, tokenizer, encoder_config và config;\n',
                'tải cả dev results ZIP và test results ZIP riêng ở cuối. Không đưa `resume.pt` lên Drive.\n',
            ]
            if task == 'nn':
                nb['cells'][0]['source'][3] = (
                    'NN B1: bỏ smoke riêng; dùng full seed44 của Đạt đã audit và source core trùng khớp. '
                    'Không cần nhập URL smoke; không tuyên bố đã chạy smoke mới.\n')
            nb['cells'][3]['source'] = [
                '## 2. Cấu hình final run đã khóa\n',
                f'\nChỉ chạy {task.upper()} {family} {model}, seed {seed}; không đổi TASK, model, seed hoặc hyperparameters.\n',
                'Split seed luôn 42. Notebook kiểm full manifest Đạt trước train.\n',
                '`SMOKE=False`, `EVALUATE_LOCAL_TEST=True`, `RESUME=None`; không refit hoặc chọn theo test.\n',
            ]
            nb['cells'][13]['source'] = [
                '## 6. Xem metrics — không train lại\n',
                '\nCell dưới chỉ đọc **dev** của checkpoint được chọn theo dev Spearman.\n',
                'Internal test nằm ở thư mục `test/` và ZIP riêng được xuất ở cell cuối.\n',
                'Không dùng điểm test để chọn seed, model hoặc sửa recipe.\n',
            ]
            nb['cells'][17]['source'] = [
                '## Bàn giao tuần 8\n',
                '\nSaved version phải có `scriptVersionId`; ghi GPU, phút vào Sheet experiments.\n',
                'Cell cuối xuất thêm `_test_results.zip` và `_FINAL_RUN.json`.\n',
                'File `_results.zip` của exporter gốc chỉ chứa **dev**, không phải internal test.\n',
                'Giữ `best.pt`, tokenizer/, encoder_config/, config.json cùng nhau.\n',
                'Drive: best checkpoint + config/tokenizer + hai results ZIP; không upload complete ZIP có resume.pt.\n',
                'Không commit kết quả, model hoặc notebook kèm output.\n',
            ]
            export = '''# Small internal-test export, without opening/downloading a multi-GB complete ZIP.
import shutil, hashlib
_test_source = RUN_ROOT / 'test/results_bundle.zip'
_test_meta, _, _test_frame = read_bundle(_test_source)
if (set(_test_frame['split']) != {'test'} or
        len(_test_frame) != WEEK8_PARTITIONS['test'] or
        set(_test_frame.context_id.astype(str)) != set(map(str, manifest['partitions']['test']))):
    raise ValueError('Incomplete internal-test export')
_prefix = f'{TASK.upper()}_{"DeBERTaV3_" if TASK == "nn" else ""}{MODEL}_seed{SEED}_full'
_test_download = PUBLISH_ROOT / f'{_prefix}_test_results.zip'
shutil.copy2(_test_source, _test_download)
_final = dict(version='week8-final-run-v1', run=WEEK8_RUN,
    recipe_sha256=WEEK8_RECIPE_SHA256, manifest_sha256=WEEK8_MANIFEST_SHA256,
    task=TASK, model=MODEL, seed=SEED, split_rows=WEEK8_PARTITIONS,
    evaluate_local_test=EVALUATE_LOCAL_TEST, smoke=SMOKE, refit=False,
    checkpoint_selection='dev_spearman',
    dev_results=f'{_prefix}_results.zip', test_results=_test_download.name,
    test_results_bytes=_test_download.stat().st_size,
    test_results_sha256=hashlib.sha256(_test_download.read_bytes()).hexdigest(),
    best_checkpoint_present=(RUN_ROOT/'best.pt').is_file(),
    repo_smoke_saved_version_url=globals().get('NN_B1_SMOKE_SAVED_VERSION_URL'))
dump(PUBLISH_ROOT / f'{_prefix}_FINAL_RUN.json', _final)
print('WEEK8_FINAL_OUTPUTS_READY', _final)
'''
            if task == 'nn':
                export = export.replace("dump(PUBLISH_ROOT / f'{_prefix}_FINAL_RUN.json', _final)",
                    "_final['validation_basis'] = NN_B1_VALIDATION_EVIDENCE\n"
                    "dump(PUBLISH_ROOT / f'{_prefix}_FINAL_RUN.json', _final)")
            nb['cells'].append(dict(cell_type='code', metadata={}, execution_count=None,
                                    outputs=[], source=export.splitlines(keepends=True)))
            nb['metadata'].setdefault('cosense', {}).update(
                task=task, model=model, backbone_family=family, training_seed=seed,
                split_seed=42, internal_test=True, default_mode='full', week=8)
            for i, cell in enumerate(nb['cells']):
                cell['metadata'] = {}
                if cell['cell_type'] == 'code':
                    cell['execution_count'] = None
                    cell['outputs'] = []
                    ast.parse(''.join(cell['source']), filename=f'{tag}:cell{i}')
            # Shared data/model/training/metric code stays byte-for-byte equal.
            for i in [6, 7, 8]:
                assert nb['cells'][i]['source'] == original['cells'][i]['source']
            path = output/f'{tag}_kaggle.ipynb'
            write_json(path, nb)
            deliveries.append(dict(task=task, model=model, seed=seed, notebook=path.name,
                bytes=path.stat().st_size, sha256=digest(path),
                source_notebook=str(source_path.relative_to(ROOT)), source_sha256=digest(source_path),
                builder_execution='generation_only', outputs_embedded=False,
                run_status_source='../../../handoff/week8/cuong.md', nn_repo_smoke_required=False,
                validation_basis='artifacts.json#nn_b1_validation' if task == 'nn' else 'existing_approved_BERT_configuration'))
    manifest_path = output/'artifacts.json'
    manifest = (json.loads(manifest_path.read_text(encoding='utf-8'))
                if manifest_path.exists() else dict(version='week8-cuong-artifacts-v1'))
    manifest['nn_b1_validation'] = evidence
    manifest['notebook_delivery'] = dict(version='week8-cuong-notebooks-v4',
        recipe_sha256=policy['recipe_sha256'], notebooks=deliveries)
    # Rebuilding source must not discard received results or validation evidence.
    write_json(manifest_path, manifest)
    return deliveries


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE)
    args = parser.parse_args()
    for delivery in build(args.output):
        print(delivery['notebook'], delivery['bytes'], 'bytes; not executed')
