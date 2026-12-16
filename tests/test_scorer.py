"""Scorer contracts checked against hand calculations and missing-value cases."""
import numpy as np
import pandas as pd
import pytest
from compartment.metrics import evaluate


def test_spearman_and_mae_by_hand():
    frame = pd.DataFrame(dict(target=['a', 'a', 'b', 'b'],
                              gold_Avg=[4.8, 4.5, 1.0, 1.3],
                              pred_Avg=[0.91, 0.62, 0.40, 0.35]))
    out = evaluate(frame, 'pv')[0]['outputs']['Avg']
    assert out['spearman']['value'] == pytest.approx(0.8)
    assert out['mae'] == pytest.approx((3.89 + 3.88 + 0.60 + 0.95) / 4)
    frame['pred_Avg'] *= -1
    assert evaluate(frame, 'pv')[0]['outputs']['Avg']['spearman']['value'] == pytest.approx(-0.8)


def test_mae_uses_pairwise_finite_rows_for_each_nn_output():
    frame = pd.DataFrame(dict(target=['a'] * 4,
        gold_ModAvg=[1, 3, np.nan, 4], pred_ModAvg=[2, 1, 0, np.inf],
        gold_HeadAvg=[2, np.nan, 4, 5], pred_HeadAvg=[2, 0, 2, 4]))
    out = evaluate(frame, 'nn')[0]['outputs']
    assert out['ModAvg']['mae'] == pytest.approx(1.5)
    assert out['ModAvg']['rmse'] == pytest.approx(np.sqrt(2.5))
    assert out['ModAvg']['n_valid'] == 2
    assert out['HeadAvg']['mae'] == pytest.approx(1)
    assert out['HeadAvg']['n_valid'] == 3


def test_mae_is_none_without_valid_pairs_and_defined_for_constant_predictions():
    frame = pd.DataFrame(dict(target=['a', 'a'], gold_Avg=[1, 3], pred_Avg=[2, 2]))
    out = evaluate(frame, 'pv')[0]['outputs']['Avg']
    assert out['mae'] == 1
    assert out['spearman']['value'] is None
    frame['pred_Avg'] = np.nan
    out = evaluate(frame, 'pv')[0]['outputs']['Avg']
    assert out['mae'] is None
    assert out['rmse'] is None
    assert out['n_valid'] == 0


from compartment.metrics import compare_systems, compare_systems_multiseed, compare_predictions


def comparison_frame(seed=42):
    # Every cluster varies in gold, so rank correlations remain defined in all draws.
    y = np.tile([0., 2., 4.], 8) + np.repeat(np.arange(8)*.03, 3)
    return pd.DataFrame(dict(context_id=[str(i) for i in range(len(y))], target=np.repeat([f't{i}' for i in range(8)],3),
        task='pv', split='dev', seed=seed, model='A', gold_Avg=y, pred_Avg=y))


def test_identical_systems_have_zero_gain_and_ci():
    a = comparison_frame()
    out = compare_systems(a,a,'pv',60)['outputs']['Avg']
    for metric in out.values():
        assert metric['gain'] == 0
        assert metric['ci95'] == [0,0]
        assert metric['probability_a_better'] == 0


def test_perfect_prediction_beats_noisy_system_in_all_metrics():
    a = comparison_frame(); b = a.copy()
    b['pred_Avg'] = 5-b.gold_Avg
    out = compare_systems(a,b,'pv',80)['outputs']['Avg']
    for metric in out.values():
        assert metric['gain'] > 0
        assert metric['ci95'][0] > 0
        assert metric['conclusion'] == 'a_better'


def test_comparison_reproducible_order_independent_and_legacy_macro_parity():
    b1 = comparison_frame(); b2 = b1.copy()
    b1['model']='B1'; b2['model']='B2'
    b1['pred_Avg'] = b1.gold_Avg+.4
    b2['pred_Avg'] = b2.gold_Avg + np.linspace(-.4,.4,len(b2))
    first=compare_systems(b2,b1,'pv',100,42)
    assert first == compare_systems(b2,b1,'pv',100,42)
    assert first == compare_systems(b2.iloc[::-1],b1.sample(frac=1,random_state=1),'pv',100,42)
    old,_=compare_predictions(b1,b2,'pv',100,42)
    macro=first['outputs']['Avg']['mae_macro']
    assert macro['gain'] == pytest.approx(old['Avg']['macro_mae_gain'])
    assert macro['ci95'] == pytest.approx(old['Avg']['ci95'])


@pytest.mark.parametrize('problem',['ids','gold','duplicates','target','split','nonfinite'])
def test_mismatched_comparisons_are_rejected(problem):
    a=comparison_frame(); b=a.copy()
    if problem=='ids':b=b.iloc[:-1]
    elif problem=='gold':b.loc[0,'gold_Avg']+=.1
    elif problem=='duplicates':b.loc[0,'context_id']=b.loc[1,'context_id']
    elif problem=='target':b.loc[0,'target']='different'
    elif problem=='split':b['split']='test'
    elif problem=='nonfinite':b.loc[0,'pred_Avg']=np.nan
    with pytest.raises(ValueError):compare_systems(a,b,'pv',10)


def test_undefined_constant_predictions_and_singletons_are_not_zero():
    a=comparison_frame(); b=a.copy();b['pred_Avg']=2.
    out=compare_systems(a,b,'pv',20)['outputs']['Avg']
    assert out['spearman']['gain'] is None
    assert out['spearman']['ci95'] is None
    assert out['spearman']['invalid_replicates']==20
    assert out['mae']['gain'] > 0
    a['target']=a.context_id; b['target']=b.context_id
    assert compare_systems(a,b,'pv',10)['outputs']['Avg']['delta_mae']['ci95'] is None


def test_cluster_delta_does_not_pair_duplicate_cluster_copies():
    a=comparison_frame().iloc[:3].copy();b=a.copy()
    b['pred_Avg']=[0.,1.,2.]
    out=compare_systems(a,b,'pv',10)['outputs']['Avg']['delta_mae']
    assert out['gain']==pytest.approx(4/3)
    assert out['ci95']==pytest.approx([4/3,4/3])


def test_multiseed_fixed_seed_ci_and_descriptive_statistics():
    pairs=[]
    for seed in [43,44]:
        a=comparison_frame(seed);b=a.copy();b['pred_Avg']+=.4
        pairs.append((a,b))
    out=compare_systems_multiseed(pairs,'pv',20)
    mae=out['outputs']['Avg']['mae']
    assert mae['mean_gain']==pytest.approx(.4)
    assert mae['sample_sd']==pytest.approx(0)
    assert mae['pooled_ci95']==pytest.approx([.4,.4])
    assert mae['conclusion']=='a_better'
    assert out['protocol']['seed_aggregation']=='fixed_fitted_seeds'
    with pytest.raises(ValueError):compare_systems_multiseed([pairs[0],pairs[0]],'pv',10)


def test_nn_outputs_are_separate_and_row_mae_differs_from_macro():
    a=comparison_frame().iloc[:7].copy();a['task']='nn'
    for output in ['ModAvg','HeadAvg']:
        a['gold_'+output]=a.gold_Avg; a['pred_'+output]=a.pred_Avg
    b=a.copy();b.loc[b.target=='t2','pred_ModAvg']+=3
    out=compare_systems(a,b,'nn',30)['outputs']
    assert out['ModAvg']['mae']['gain'] != out['ModAvg']['mae_macro']['gain']
    assert out['HeadAvg']['mae']['gain']==0


def test_legacy_sampler_preserves_original_rng_ci():
    a=comparison_frame();b=a.copy();a['model']='B1';b['model']='B2'
    a['pred_Avg']+=np.linspace(.1,.8,len(a))
    result,_=compare_predictions(a,b,'pv',60,7)
    gain=(a.pred_Avg-a.gold_Avg).abs().groupby(a.target).mean().to_numpy()
    rng=np.random.default_rng(7)
    original=[float(rng.choice(gain,len(gain),replace=True).mean()) for _ in range(60)]
    assert result['Avg']['ci95']==pytest.approx(np.quantile(original,[.025,.975]))


def test_cli_writes_json_and_refuses_overwrite(tmp_path):
    import json
    import subprocess
    import sys
    import zipfile
    from pathlib import Path
    frame=comparison_frame()
    source=tmp_path/'fixture.zip'
    with zipfile.ZipFile(source,'w') as archive:
        archive.writestr('run_metadata.json',json.dumps(dict(task='pv',model='A',seed=42,output_order=['Avg'])))
        archive.writestr('metrics.json','{}')
        archive.writestr('predictions.tsv',frame.to_csv(sep='\t',index=False))
        archive.writestr('error_analysis.tsv',frame.to_csv(sep='\t',index=False))
    cli=Path(__file__).resolve().parents[1]/'scripts/compare.py'
    output=tmp_path/'comparison.json'
    command=[sys.executable,str(cli),str(source),str(source),'--replicates','10','--json',str(output)]
    run=subprocess.run(command,capture_output=True,text=True)
    assert run.returncode==0,run.stderr
    assert '| Avg | rmse |' in run.stdout
    assert json.loads(output.read_text())['outputs']['Avg']['rmse']['gain']==0
    assert subprocess.run(command,capture_output=True).returncode==2



def test_multiseed_uses_shared_draws_and_is_order_independent():
    pairs=[]
    for seed in [43,44]:
        a=comparison_frame(seed); b=a.copy()
        variation=np.repeat(np.arange(8)*.1,3)
        if seed==43: b['pred_Avg']+=variation
        else: a['pred_Avg']+=variation
        pairs.append((a,b))
    first=compare_systems_multiseed(pairs,'pv',80,42)
    assert first==compare_systems_multiseed(pairs[::-1],'pv',80,42)
    for values in first['outputs']['Avg'].values():
        assert values['gain']==pytest.approx(0,abs=1e-12)
        assert values['pooled_ci95']==pytest.approx([0,0],abs=1e-12)
    pairs[1][0].loc[0,'gold_Avg']+=.01
    pairs[1][1].loc[0,'gold_Avg']+=.01
    with pytest.raises(ValueError,match='different data'):
        compare_systems_multiseed(pairs,'pv',20)


def test_incomplete_correlation_bootstrap_never_declares_winner():
    a=comparison_frame().iloc[:6].copy();b=a.copy()
    a['gold_Avg']=[0,0,0,1,1,1]
    a['pred_Avg']=a.gold_Avg
    b['gold_Avg']=a.gold_Avg
    b['pred_Avg']=1-a.gold_Avg
    out=compare_systems(a,b,'pv',100,42)['outputs']['Avg']['spearman']
    assert out['gain']>0
    assert out['invalid_replicates']>0
    assert out['conclusion']=='incomplete_bootstrap'
    pooled=compare_systems_multiseed([(a,b)],'pv',100,42)['outputs']['Avg']['spearman']
    assert pooled['invalid_replicates']==out['invalid_replicates']
    assert pooled['conclusion']=='incomplete_bootstrap'


def test_cli_fixed_seed_pairs_exports_conditional_ci(tmp_path):
    import json
    import subprocess
    import sys
    import zipfile
    from pathlib import Path
    paths=[]
    for seed in [43,44]:
        for model in ['A','B']:
            frame=comparison_frame(seed)
            frame['model']=model
            if model=='B': frame['pred_Avg']+=.4
            path=tmp_path/f'{model}_{seed}.zip'
            with zipfile.ZipFile(path,'w') as archive:
                archive.writestr('run_metadata.json',json.dumps(dict(task='pv',model=model,seed=seed,output_order=['Avg'])))
                archive.writestr('metrics.json','{}')
                for name in ['predictions.tsv','error_analysis.tsv']:
                    archive.writestr(name,frame.to_csv(sep='\t',index=False))
            paths.append(str(path))
    cli=Path(__file__).resolve().parents[1]/'scripts/compare.py'
    output=tmp_path/'pooled.json'
    run=subprocess.run([sys.executable,str(cli),*paths[:2],'--seed-pair',*paths[2:],
                        '--replicates','20','--json',str(output)],capture_output=True,text=True)
    assert run.returncode==0,run.stderr
    result=json.loads(output.read_text())
    assert result['training_seeds']==[43,44]
    assert result['outputs']['Avg']['mae']['pooled_ci95']==pytest.approx([.4,.4])
    assert 'not future-training uncertainty' in run.stdout



def test_optional_text_columns_must_match_on_both_sides():
    a=comparison_frame();b=a.copy();a['context']='fixture'
    with pytest.raises(ValueError,match='text column coverage'):
        compare_systems(a,b,'pv',10)


@pytest.mark.parametrize('problem',['seed','model','config_seed'])
def test_cli_rejects_mislabeled_bundle_metadata(tmp_path,problem):
    import importlib.util
    import json
    import zipfile
    from pathlib import Path
    spec=importlib.util.spec_from_file_location('compare_cli',Path(__file__).resolve().parents[1]/'scripts/compare.py')
    cli=importlib.util.module_from_spec(spec);spec.loader.exec_module(cli)
    frame=comparison_frame()
    source=tmp_path/'wrong_seed.zip'
    meta=dict(task='pv',model='A',seed=42,output_order=['Avg'])
    if problem=='seed':meta['seed']=44
    elif problem=='model':meta['model']='wrong'
    else:meta['config']={'seed':44}
    with zipfile.ZipFile(source,'w') as archive:
        archive.writestr('run_metadata.json',json.dumps(meta))
        archive.writestr('metrics.json','{}')
        for name in ['predictions.tsv','error_analysis.tsv']:
            archive.writestr(name,frame.to_csv(sep='\t',index=False))
    with pytest.raises(ValueError,match='mismatch'):
        cli.compare_bundles(source,source,10)


def test_pooled_ci_matches_independent_resampling_with_evaluate():
    pairs=[]
    for seed in [43,44]:
        a=comparison_frame(seed).iloc[:9].copy();b=a.copy()
        a['pred_Avg']+=np.linspace(-.4,.2,len(a))*(seed-41)
        b['pred_Avg']+=np.linspace(.8,-.1,len(b))
        pairs.append((a,b))
    observed=compare_systems_multiseed(pairs,'pv',40,9)['outputs']['Avg']
    groups=sorted(pairs[0][0].target.unique())
    rng=np.random.default_rng(9)
    gains={k:[] for k in ['spearman','rmse','mae','delta_mae']}
    for _ in range(40):
        draw=rng.choice(groups,len(groups),replace=True)
        seed_metrics=[]
        for a,b in pairs:
            outputs=[]
            for frame in [a,b]:
                copies=[]
                for copy_index,target in enumerate(draw):
                    part=frame[frame.target==target].copy()
                    part['target']=f'copy_{copy_index}'
                    copies.append(part)
                outputs.append(evaluate(pd.concat(copies,ignore_index=True),'pv')[0]['outputs']['Avg'])
            av,bv=outputs
            seed_metrics.append(dict(spearman=av['spearman']['value']-bv['spearman']['value'],
                rmse=bv['rmse']-av['rmse'],mae=bv['mae']-av['mae'],delta_mae=bv['delta_mae_macro']-av['delta_mae_macro']))
        for key in gains:gains[key].append(np.mean([v[key] for v in seed_metrics]))
    for key,values in gains.items():
        assert observed[key]['pooled_ci95']==pytest.approx(np.quantile(values,[.025,.975]))


@pytest.mark.parametrize('side', [0, 1])
def test_multiseed_rejects_model_change_on_either_side(side):
    pairs = []
    for seed in [43, 44]:
        a = comparison_frame(seed); b = a.copy()
        a['model'] = 'B2'; b['model'] = 'B1'
        pairs.append((a, b))
    # A and B may be different models, but each must stay fixed across seeds.
    assert compare_systems_multiseed(pairs, 'pv', 5)['training_seeds'] == [43, 44]
    pairs[1][side]['model'] = 'other'
    with pytest.raises(ValueError, match='Model identity differs'):
        compare_systems_multiseed(pairs, 'pv', 5)


@pytest.mark.parametrize('model', [None, '', ' ', 'other'])
def test_multiseed_rejects_invalid_model_column(model):
    a = comparison_frame(); b = a.copy()
    if model == 'other':
        a.loc[0, 'model'] = model
    else:
        a['model'] = model
    with pytest.raises(ValueError, match='one model'):
        compare_systems_multiseed([(a, b)], 'pv', 5)


@pytest.mark.parametrize('side', [0, 1])
def test_multiseed_rejects_model_column_missing_in_only_one_seed(side):
    pairs = [(comparison_frame(seed), comparison_frame(seed)) for seed in [43, 44]]
    pairs[1] = tuple(frame.drop(columns='model') if index == side else frame
                     for index, frame in enumerate(pairs[1]))
    with pytest.raises(ValueError, match='Model identity differs'):
        compare_systems_multiseed(pairs, 'pv', 5)


def test_multiseed_accepts_unlabeled_frames_consistently():
    pairs = [(comparison_frame(seed).drop(columns='model'),
              comparison_frame(seed).drop(columns='model')) for seed in [43, 44]]
    assert compare_systems_multiseed(pairs, 'pv', 5)['training_seeds'] == [43, 44]


@pytest.mark.parametrize('changed_side', [None, 0, 1])
def test_cli_checks_model_metadata_across_seeds_without_frame_model(tmp_path, changed_side):
    import importlib.util
    import json
    import zipfile
    from pathlib import Path
    spec = importlib.util.spec_from_file_location('compare_cli', Path(__file__).resolve().parents[1]/'scripts/compare.py')
    cli = importlib.util.module_from_spec(spec); spec.loader.exec_module(cli)
    paths = []
    for seed in [43, 44]:
        pair = []
        for side, model in enumerate(['B2', 'B1']):
            if seed == 44 and side == changed_side:
                model = 'other'
            path = tmp_path/f'{side}_{seed}.zip'
            frame = comparison_frame(seed).drop(columns='model')
            with zipfile.ZipFile(path, 'w') as archive:
                archive.writestr('run_metadata.json', json.dumps(dict(task='pv', model=model,
                    seed=seed, config={'seed': seed}, output_order=['Avg'])))
                archive.writestr('metrics.json', '{}')
                for name in ['predictions.tsv', 'error_analysis.tsv']:
                    archive.writestr(name, frame.to_csv(sep='\t', index=False))
            pair.append(path)
        paths.append(pair)
    if changed_side is None:
        assert cli.compare_seed_bundles(paths, 5)['training_seeds'] == [43, 44]
    else:
        with pytest.raises(ValueError, match='Model identity differs'):
            cli.compare_seed_bundles(paths, 5)
