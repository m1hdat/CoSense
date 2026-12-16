"""Compare A vs B results ZIPs with paired expression-bootstrap CI95."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from compartment.artifacts import read_bundle
from compartment.metrics import compare_systems, compare_systems_multiseed


def markdown(result):
    lines = ['Positive gain = A better. Exploratory expression-bootstrap CI; metric labels do not imply system-level adoption.', '',
        '| Output | Metric | A | B | Gain | CI95 | Bootstrap win fraction | Valid draws | Exploratory label |',
        '|---|---|---:|---:|---:|---|---:|---|---|']
    def fmt(value):
        return 'NA' if value is None else f'{value:.6f}'
    for output, metrics in result['outputs'].items():
        for metric, values in metrics.items():
            interval = 'NA' if values['ci95'] is None else '['+', '.join(fmt(x) for x in values['ci95'])+']'
            lines.append(f"| {output} | {metric} | {fmt(values['a'])} | {fmt(values['b'])} | {fmt(values['gain'])} | {interval} | {fmt(values['probability_a_better'])} | {values['valid_replicates']}/{result['replicates']} | {values['conclusion']} |")
    if 'training_seeds' in result:
        lines += ['', f"Fixed fitted seeds: {result['training_seeds']}. Pooled CI covers expression sampling, not future-training uncertainty."]
    lines += ['', '`mae` weights rows; `mae_macro` weights expressions and is the legacy-parity diagnostic.',
              'Bootstrap win frequency is not a p-value or posterior probability. Undefined draws are reported.']
    return '\n'.join(lines)+'\n'


def _read_system_bundle(path):
    meta, metrics, frame = read_bundle(path)
    for column in ['model', 'seed']:
        if column in frame:
            if frame[column].isna().any() or frame[column].nunique(dropna=False) != 1 or frame[column].iloc[0] != meta.get(column):
                raise ValueError('Bundle metadata/frame mismatch: '+column)
    if 'seed' in (meta.get('config') or {}) and meta['config']['seed'] != meta.get('seed'):
        raise ValueError('Bundle config/metadata seed mismatch')
    return meta, metrics, frame


def compare_bundles(a_path, b_path, replicates=2000, seed=42):
    ma, _, a = _read_system_bundle(a_path)
    mb, _, b = _read_system_bundle(b_path)
    if ma['task'] != mb['task']:
        raise ValueError('Bundle tasks differ')
    result = compare_systems(a, b, ma['task'], replicates, seed)
    result['sources'] = {name: dict(filename=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        model=meta['model'], training_seed=meta.get('seed'), config=meta.get('config'), packages=meta.get('packages'))
        for name, path, meta in [('a', Path(a_path), ma), ('b', Path(b_path), mb)]}
    return result


def compare_seed_bundles(paths, replicates=10000, seed=42):
    pairs, sources, recipes = [], [], None
    models = None
    task = None
    for a_path, b_path in paths:
        ma, _, a = _read_system_bundle(a_path); mb, _, b = _read_system_bundle(b_path)
        if ma['task'] != mb['task'] or task is not None and ma['task'] != task:
            raise ValueError('Bundle tasks differ')
        task = ma['task']
        current_models = (ma.get('model'), mb.get('model'))
        if any(not isinstance(model, str) or not model.strip() for model in current_models):
            raise ValueError('Each bundle must identify one model')
        if models is not None and models != current_models:
            raise ValueError('Model identity differs across seed pairs')
        models = current_models
        current = [{k:v for k,v in (meta.get('config') or {}).items() if k!='seed'} for meta in [ma,mb]]
        if recipes is not None and recipes != current:
            raise ValueError('Non-seed recipe differs across seed pairs')
        recipes = current
        pairs.append((a,b))
        sources.append({name:dict(filename=Path(path).name,model=meta['model'],training_seed=meta.get('seed'),
            packages=meta.get('packages'),config=meta.get('config'),
            sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest())
            for name,path,meta in [('a',a_path,ma),('b',b_path,mb)]})
    result = compare_systems_multiseed(pairs,task,replicates,seed)
    result['sources']=sorted(sources,key=lambda source:int(source['a']['training_seed']))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('a', type=Path)
    parser.add_argument('b', type=Path)
    parser.add_argument('--replicates', type=int, default=10000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--seed-pair', nargs=2, action='append', type=Path, default=[], metavar=('A_ZIP','B_ZIP'), help='Additional paired training seed for fixed-fitted-seed CI')
    parser.add_argument('--json', type=Path, help='Optional new JSON output file (never overwrites)')
    args = parser.parse_args()
    try:
        if args.json and args.json.exists():
            raise ValueError('JSON output already exists')
        result = (compare_seed_bundles([(args.a,args.b)]+[tuple(pair) for pair in args.seed_pair],args.replicates,args.seed)
                  if args.seed_pair else compare_bundles(args.a,args.b,args.replicates,args.seed))
        if args.json:
            args.json.parent.mkdir(parents=True, exist_ok=True)
            with args.json.open('x') as file:
                json.dump(result, file, indent=2, allow_nan=False); file.write('\n')
        print(markdown(result), end='')
    except (ValueError, OSError, KeyError) as error:
        parser.exit(2, f'Comparison failed: {error}\n')


if __name__ == '__main__':
    main()
