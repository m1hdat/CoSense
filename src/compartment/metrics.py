"""Pairwise-complete evaluation; undefined correlations are None, never zero."""
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from .data import SCHEMAS


def correlation(a,b):
    a=np.asarray(a,dtype=float); b=np.asarray(b,dtype=float); valid=np.isfinite(a)&np.isfinite(b)
    a=a[valid]; b=b[valid]
    reason=None
    if len(a)<2: reason='fewer_than_two'
    elif np.ptp(a)==0 or np.ptp(b)==0: reason='constant'
    return dict(value=None if reason else float(spearmanr(a,b).statistic),n=len(a),reason=reason)


def evaluate(frame, task):
    results={}; statistics=[]
    for output in SCHEMAS[task]['labels']:
        y=pd.to_numeric(frame['gold_'+output],errors='coerce'); p=pd.to_numeric(frame['pred_'+output],errors='coerce')
        valid=np.isfinite(y)&np.isfinite(p); f=frame.loc[valid].copy()
        f['_y']=y[valid]; f['_p']=p[valid]
        target_stats=[]; deltas=[]; pairs=0
        for target,g in f.groupby('target',sort=True):
            if len(g)<2: continue
            sy=0. if np.ptp(g['_y'])==0 else float(np.std(g['_y'],ddof=0))
            sp=0. if np.ptp(g['_p'])==0 else float(np.std(g['_p'],ddof=0))
            target_stats.append(dict(target=target,output=output,n=len(g),gold_sd=sy,pred_sd=sp))
            values=g[['_y','_p']].to_numpy()
            errors=[abs((a[0]-b[0])-(a[1]-b[1])) for a,b in combinations(values,2)]
            pairs+=len(errors); deltas.append(float(np.mean(errors)))
        statistics.extend(target_stats)
        results[output]=dict(spearman=correlation(y,p),rmse=float(np.sqrt(np.mean((y[valid]-p[valid])**2))) if valid.any() else None, mae=float(np.mean(np.abs(y[valid]-p[valid]))) if valid.any() else None,
                             n_valid=int(valid.sum()),n_total=len(frame),
                             context_variance=correlation([s['gold_sd'] for s in target_stats],[s['pred_sd'] for s in target_stats]),
                             delta_mae_macro=float(np.mean(deltas)) if deltas else None,
                             delta_targets=len(deltas),delta_pairs=pairs)
    vals=[v['spearman']['value'] for v in results.values() if v['spearman']['value'] is not None]
    return dict(outputs=results,mean_valid_output_spearman=float(np.mean(vals)) if vals else None,
                valid_spearman_outputs=len(vals),policy=dict(ddof=0,ties='average ranks',missing='pairwise finite',
                singletons='excluded from SD and deltas',undefined='null with reason and coverage')),pd.DataFrame(statistics)


def compare_predictions(b1,b2,task,replicates=1000,seed=42):
    """Paired target-cluster bootstrap of macro target MAE gain (positive = B2 better)."""
    keys=['task','context_id','target']
    for col in ['seed','split','task']:
        if set(b1[col].unique())!=set(b2[col].unique()) or b1[col].nunique()!=1:
            raise ValueError('Paired identity mismatch: '+col)
    if set(b1['model'])!={'B1'} or set(b2['model'])!={'B2'}: raise ValueError('Expected B1 then B2')
    if b1.duplicated(keys).any() or b2.duplicated(keys).any(): raise ValueError('Duplicate prediction IDs')
    if set(map(tuple,b1[keys].to_numpy()))!=set(map(tuple,b2[keys].to_numpy())): raise ValueError('Prediction coverage differs')
    f=b1.merge(b2,on=keys,suffixes=('_b1','_b2'),validate='one_to_one'); out={}; rng=np.random.default_rng(seed)
    for o in SCHEMAS[task]['labels']:
        a=f['gold_'+o+'_b1'].to_numpy(float); b=f['gold_'+o+'_b2'].to_numpy(float)
        if not np.allclose(a,b,equal_nan=True): raise ValueError('Gold mismatch')
        gain=np.abs(a-f['pred_'+o+'_b1'])-np.abs(a-f['pred_'+o+'_b2'])
        f['context_gain_'+o]=gain
        means=f.assign(_gain=gain).groupby('target')['_gain'].mean().dropna().to_numpy()
        if len(means):
            boot=[float(rng.choice(means,len(means),replace=True).mean()) for _ in range(replicates)]
            out[o]=dict(macro_mae_gain=float(means.mean()),ci95=list(map(float,np.quantile(boot,[.025,.975]))),targets=len(means),replicates=replicates)
        else: out[o]=dict(macro_mae_gain=None,ci95=None,targets=0)
    return out,f


def error_groups(frame,task):
    """Descriptive RQ3 associations, no inferred semantic metadata."""
    f=frame.copy(); group_columns=['alignment_status']
    if 'fallback_reason' in f:
        f['used_fallback']=f['fallback_reason'].fillna('').astype(str).str.len()>0
        group_columns.append('used_fallback')
    if 'truncated' in f: group_columns.append('truncated')
    for col in ['context_length','subword_count']:
        if col in f:
            f[col+'_bin']=pd.qcut(f[col],q=4,duplicates='drop').astype(str)
            group_columns.append(col+'_bin')
    rows=[]
    for col in group_columns:
        for value,g in f.groupby(col,dropna=False):
            for o in SCHEMAS[task]['labels']:
                error=(g['gold_'+o]-g['pred_'+o]).abs()
                rows.append(dict(group=col,value=str(value),output=o,rows=len(g),valid=int(error.notna().sum()),
                                 targets=g['target'].nunique(),mae=float(error.mean()) if error.notna().any() else None))
    return pd.DataFrame(rows)


def _cluster_samples(values, replicates, rng):
    """Cluster sampler for the new local API; matches the legacy sampling convention."""
    for _ in range(replicates):
        yield rng.choice(values, len(values), replace=True)


def _paired_systems(a, b, task):
    if task not in SCHEMAS:
        raise ValueError('Unknown task')
    labels = SCHEMAS[task]['labels']
    required = ['context_id', 'target', 'task', 'split'] + [prefix+o for o in labels for prefix in ['gold_', 'pred_']]
    frames = []
    for source in [a, b]:
        missing = set(required)-set(source)
        if missing:
            raise ValueError('Missing columns: '+', '.join(sorted(missing)))
        f = source.copy()
        if f.empty or f[['context_id', 'target']].isna().any().any():
            raise ValueError('Empty frame or missing identity')
        for col in ['context_id', 'target']:
            f[col] = f[col].astype(str)
            if f[col].str.strip().eq('').any():
                raise ValueError('Empty identity')
        if f.context_id.duplicated().any():
            raise ValueError('Duplicate IDs')
        if set(f.task) != {task} or f['split'].nunique(dropna=False) != 1 or f['split'].isna().any():
            raise ValueError('Task/split mismatch')
        for col in [p+o for o in labels for p in ['gold_', 'pred_']]:
            f[col] = pd.to_numeric(f[col], errors='coerce')
            if not np.isfinite(f[col]).all():
                raise ValueError('Nonfinite gold/prediction: '+col)
        frames.append(f.set_index('context_id').sort_index())
    a, b = frames
    if not a.index.equals(b.index):
        raise ValueError('Prediction ID coverage differs; intersection is not allowed')
    for col in ['target', 'task', 'split'] + ['gold_'+o for o in labels]:
        if not np.array_equal(a[col].to_numpy(), b[col].to_numpy()):
            raise ValueError('Paired identity/gold mismatch: '+col)
    for col in ['context', 'part1', 'part2']:
        if (col in a) != (col in b):
            raise ValueError('Paired text column coverage differs: '+col)
        if col in a and not a[col].equals(b[col]):
            raise ValueError('Paired text mismatch: '+col)
    return a, b


def _difference_summary(a, b, samples, higher_is_better=False):
    values = np.asarray([x for x in samples if x is not None and np.isfinite(x)], dtype=float)
    delta = (a-b if higher_is_better else b-a) if a is not None and b is not None else None
    ci = list(map(float, np.quantile(values, [.025, .975]))) if len(values) else None
    complete = len(values) == len(samples) and len(samples) > 0
    conclusion = 'undefined'
    if delta is not None and ci is not None:
        conclusion = ('a_better' if ci[0] > 0 else 'b_better' if ci[1] < 0 else 'not_distinguished') if complete else 'incomplete_bootstrap'
    return dict(a=a, b=b, gain=delta, ci95=ci,
                probability_a_better=float(np.mean(values > 0)) if len(values) else None,
                valid_replicates=len(values), invalid_replicates=len(samples)-len(values),
                conclusion=conclusion, decision_status='adopted_exploratory_protocol')


def _system_comparison(a, b, task, replicates, seed):
    if isinstance(replicates, bool) or not isinstance(replicates, (int, np.integer)) or replicates < 1:
        raise ValueError('replicates must be a positive integer')
    a, b = _paired_systems(a, b, task)
    targets = sorted(a.target.unique())
    groups = [np.flatnonzero(a.target.to_numpy() == t) for t in targets]
    rng = np.random.default_rng(seed)
    outputs, distributions = {}, {}
    for output in SCHEMAS[task]['labels']:
        y = a['gold_'+output].to_numpy(float)
        pa, pb = [f['pred_'+output].to_numpy(float) for f in [a, b]]
        def metrics(pred, counts):
            # Repeated cluster copies stay separate for delta MAE. Never create
            # additional within-expression pairs across bootstrap copies.
            idx = np.concatenate([np.tile(g, int(c)) for g, c in zip(groups, counts) if c])
            error = pred[idx]-y[idx]
            rho = correlation(y[idx], pred[idx])['value']
            macro = float(np.average(group_mae[id(pred)], weights=counts))
            eligible = delta_eligible
            delta = float(np.average(group_delta[id(pred)][eligible], weights=counts[eligible])) if counts[eligible].sum() else None
            return dict(spearman=rho, rmse=float(np.sqrt(np.mean(error**2))), mae=float(np.mean(np.abs(error))),
                        delta_mae=delta, mae_macro=macro)
        group_mae, group_delta = {}, {}
        delta_eligible = np.array([len(g) >= 2 for g in groups])
        for pred in [pa, pb]:
            group_mae[id(pred)] = np.array([np.mean(np.abs(pred[g]-y[g])) for g in groups])
            group_delta[id(pred)] = np.array([np.mean([abs((y[i]-y[j])-(pred[i]-pred[j])) for i, j in combinations(g, 2)]) if len(g)>1 else 0. for g in groups])
        ma, mb = metrics(pa, np.ones(len(groups), dtype=int)), metrics(pb, np.ones(len(groups), dtype=int))
        draws = {k: [] for k in ma}
        for sample in _cluster_samples(np.arange(len(groups)), replicates, rng):
            counts = np.bincount(sample, minlength=len(groups))
            va, vb = metrics(pa, counts), metrics(pb, counts)
            for key in draws:
                draws[key].append(None if va[key] is None or vb[key] is None else va[key]-vb[key] if key=='spearman' else vb[key]-va[key])
        outputs[output] = {k: _difference_summary(ma[k], mb[k], draws[k], k=='spearman') for k in ma}
        distributions[output] = draws
    report = dict(task=task, split=a['split'].iloc[0], rows=len(a), targets=len(groups), replicates=int(replicates), seed=seed,
        outputs=outputs, protocol=dict(unit='expression', paired=True, interval='percentile 2.5/97.5',
            positive_gain='A better', mae='row weighted', mae_macro='expression weighted, legacy parity diagnostic',
            delta_mae='expression macro; repeated cluster copies remain distinct',
            undefined='null; invalid replicate counts reported; incomplete CI is conditional on defined draws',
            decision_rule='Exploratory per metric/output: complete CI entirely >0 A better, entirely <0 B better, otherwise not distinguished',
            protocol_version='cosense-expression-percentile-v1',
            multiplicity='unadjusted exploratory CIs; not a system-level adoption rule',
            seed_aggregation='not performed by compare_systems; CI is conditional on fitted systems'))
    return report, distributions


def compare_systems(a, b, task, replicates=2000, seed=42):
    """Paired expression bootstrap for arbitrary systems, strictly matched IDs/gold.

    MAE is row-weighted; mae_macro is separately reported for legacy parity.
    Constant correlations remain undefined. Labels follow the adopted exploratory protocol.
    """
    return _system_comparison(a, b, task, replicates, seed)[0]


def compare_systems_multiseed(pairs, task, replicates=2000, seed=42):
    """Fixed-fitted-seed CI using the same expression draw for every seed pair.

    The interval estimates expression-sampling uncertainty conditional on these
    fitted models. It does not bootstrap seeds or estimate future-training noise.
    """
    if not pairs:
        raise ValueError('At least one seed pair required')
    records, seen = [], set()
    reference = None
    model_reference = None
    for a, b in pairs:
        aa, bb = _paired_systems(a, b, task)
        models = []
        for frame in [aa, bb]:
            model = None
            if 'model' in frame:
                if frame.model.isna().any() or frame.model.nunique(dropna=False) != 1:
                    raise ValueError('Each frame must identify one model')
                model = frame.model.iloc[0]
                if not isinstance(model, str) or not model.strip():
                    raise ValueError('Each frame must identify one model')
            models.append(model)
            if 'seed' not in frame or frame.seed.nunique(dropna=False) != 1 or frame.seed.isna().any():
                raise ValueError('Each frame must identify one training seed')
        if model_reference is not None and models != model_reference:
            raise ValueError('Model identity differs across seed pairs')
        model_reference = models
        try:
            training_seed = int(aa.seed.iloc[0])
            other_seed = int(bb.seed.iloc[0])
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError('Training seed must be an integer') from error
        if training_seed != aa.seed.iloc[0] or other_seed != bb.seed.iloc[0]:
            raise ValueError('Training seed must be an integer')
        if training_seed != other_seed or training_seed in seen:
            raise ValueError('Seed pairs must match and training seeds must be unique')
        seen.add(training_seed)
        columns = ['task','split','target'] + ['gold_'+o for o in SCHEMAS[task]['labels']]
        columns += [c for c in ['context','part1','part2'] if c in aa]
        identity = aa[columns]
        if reference is not None and not reference.equals(identity):
            raise ValueError('Cannot aggregate seeds with different data/gold/text')
        reference = identity
        # Canonical ID/target order, equal group counts and reset RNG guarantee
        # exactly the same draw at each replicate in every fitted seed.
        comparison, draws = _system_comparison(a,b,task,replicates,seed)
        records.append((training_seed, comparison, draws))
    records.sort(key=lambda r:r[0])
    outputs = {}
    for output in SCHEMAS[task]['labels']:
        outputs[output] = {}
        for metric in records[0][1]['outputs'][output]:
            results = [r[1]['outputs'][output][metric] for r in records]
            gains = [r['gain'] for r in results]
            defined = all(g is not None for g in gains)
            mean_a = float(np.mean([r['a'] for r in results])) if all(r['a'] is not None for r in results) else None
            mean_b = float(np.mean([r['b'] for r in results])) if all(r['b'] is not None for r in results) else None
            samples = np.array([[np.nan if v is None else v for v in r[2][output][metric]] for r in records])
            # An undefined seed in a draw invalidates that pooled draw; never
            # average just the convenient subset of fitted seeds.
            pooled = [float(np.mean(col)) if np.isfinite(col).all() else None for col in samples.T]
            result = _difference_summary(mean_a, mean_b, pooled, metric=='spearman')
            result.update(mean_gain=float(np.mean(gains)) if defined else None,
                sample_sd=float(np.std(gains,ddof=1)) if defined and len(gains)>1 else None,
                defined_seeds=sum(g is not None for g in gains), total_seeds=len(gains),
                pooled_ci95=result['ci95'])
            outputs[output][metric] = result
    return dict(per_seed=[dict(training_seed=r[0],comparison=r[1]) for r in records],
        outputs=outputs, replicates=int(replicates), seed=seed, training_seeds=[r[0] for r in records],
        protocol=dict(version='cosense-expression-percentile-v1', seed_aggregation='fixed_fitted_seeds',
            expression_draw='same paired expression sample for all seed pairs',
            effect='mean of within-seed metric gains; never metric of concatenated seed rows',
            uncertainty='expression sampling conditional on supplied fitted models; not future-training uncertainty',
            multiplicity='unadjusted exploratory CIs; no automatic model adoption',
            training_seed_count_note='Fewer than 3 seeds: limited evidence' if len(records)<3 else 'Training-seed sample remains limited'))
