"""Package source-only Kaggle delivery ZIPs and record the observed evidence boundary."""
import ast
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[3]


def package(week, name, expected_notebooks, extra):
    folder = ROOT / f'scripts/week{week}/dat'
    notebooks = sorted(folder.glob('*.ipynb'))
    if len(notebooks) != expected_notebooks:
        raise ValueError('Unexpected notebook count')
    for path in notebooks:
        nb = json.loads(path.read_text(encoding='utf-8'))
        for cell in nb['cells']:
            if cell['cell_type'] == 'code':
                ast.parse(''.join(cell['source']))
                if cell['outputs'] or cell['execution_count'] is not None:
                    raise ValueError('Refuse a notebook containing executed outputs')
    files = notebooks + [folder / p for p in extra]
    path = ROOT / 'output' / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as z:
        for item in files:
            z.write(item, item.name)
    with zipfile.ZipFile(path) as z:
        if z.testzip() is not None or set(z.namelist()) != {f.name for f in files}:
            raise ValueError('Delivery archive verification failed')
        for item in files:
            if z.read(item.name) != item.read_bytes():
                raise ValueError('Delivery bytes differ from reviewed source')
    return dict(name=path.name, version=path.stem, bytes=path.stat().st_size,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(), crc_ok=True,
                notebook_count=len(notebooks), members=[f.name for f in files])


if __name__ == '__main__':
    evidence = dict(
        prepared_on='2026-12-14', branch='mdat/week6',
        tests=dict(full_suite_passed=48, skipped=1, failed=0, skip_reason='streamlit not installed; web test module skipped',
                   new_contract_tests_passed=13),
        week6=dict(status='RUNS_AND_REPORT_COMPLETE_ON_SELECTED_SPLIT', smoke_runs_verified=3, received_full_runs=5, reusable_existing_bert_full_runs=4,
                   distinct_required_full_runs_verified=7, required_full_runs=7,
                   remaining_roberta_nn_full_seeds=[], saved_version_urls_missing=True,
                   evidence_handoff='user_confirmed_uploaded_to_drive', drive_independently_verified=False,
                   additional_kaggle_urls_required_by_user=False,
                   user_selected_dev_rows=dict(nn=504, pv=231), team_plan_dev_rows=dict(nn=505, pv=236),
                   team_plan_satisfied=False, source_notebooks_default_smoke=False,
                   week5_pr_created=False, week5_pr_error='GitHub connector 403 Resource not accessible by integration'),
        week7=dict(status='PREPARATION_ONLY', final_recipe_verified_merged=False, gpu_runs_executed=0,
                   templates=4, predict_notebooks=1, final_full_runs_required=12,
                   default_smoke=True, full_requires_recorded_locked_recipe=True,
                   github_approval_automatically_verified=False, actual_dev_replay_executed=False),
        checkpoint_inference_executed_this_task=False, native_tex_available=False, pdf_built=False,
        packages=[package(6, 'week6_dat_full_ready_20261214.zip', 3, ['README.md']),
                  package(7, 'week7_dat_preparation_20261213.zip', 5, ['README.md', 'recipe_final.template.json'])])
    Path(__file__).with_name('DELIVERY_STATUS.json').write_text(json.dumps(evidence, indent=2)+'\n', encoding='utf-8')
    for p in evidence['packages']:
        print('PASS source delivery:', p['name'], p['bytes'], 'bytes')
