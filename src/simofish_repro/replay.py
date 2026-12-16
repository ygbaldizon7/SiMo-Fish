"""CPU replay: paired-observation statistics and frozen-reference agreement."""
import json
import platform
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from .metrics import agreement, perturbation_statistics, INDIVIDUAL, GROUP
from .dataset import audit

TEST = 'test_analysis'
VAL = 'validation_analysis'
ERROR = 'controlled_error'


def read(root, pack, relative):
    return pd.read_csv(Path(root)/'data/results'/pack/(relative+'.gz'))


def compare(actual, expected, keys, columns=None, atol=1e-7, rtol=1e-8):
    """Fail on missing/duplicate rows and numeric disagreement, including NaN mismatch."""
    for label, frame in [('actual',actual),('expected',expected)]:
        if frame.duplicated(keys).any():
            raise AssertionError(f'Duplicate {label} keys: {keys}')
    a=actual.set_index(keys).sort_index();b=expected.set_index(keys).sort_index()
    if not a.index.equals(b.index):
        raise AssertionError(f'Row identities differ for keys {keys}: {len(a)} versus {len(b)}')
    columns=columns or list(b.select_dtypes(include=['number','bool']).columns)
    errors={}
    for c in columns:
        x=a[c].to_numpy(float);y=b[c].to_numpy(float)
        if not np.allclose(x,y,atol=atol,rtol=rtol,equal_nan=True):
            delta=np.abs(x-y)
            errors[c]=float(np.nanmax(delta)) if np.isfinite(delta).any() else 'NaN mismatch'
    if errors:
        raise AssertionError(f'Numeric comparison failed: {errors}')
    return {'rows':len(a),'numeric_columns':len(columns),'atol':atol,'rtol':rtol,'status':'PASS'}


def fidelity(root, pack, prefix=''):
    rows=[]
    for level, names in [('individual',INDIVIDUAL),('group',GROUP)]:
        pairs=read(root,pack,prefix+level+'_behavioral_fidelity_pairs.csv')
        for (tier,method),d in pairs.groupby(['tier','method'],sort=False):
            for descriptor in names:
                stats=agreement(d['ref_'+descriptor],d['pred_'+descriptor],d.clip_id)
                rows.append(dict(tier=tier,method=method,level=level,descriptor=descriptor,**stats))
    return pd.DataFrame(rows)


def core_summary(stats):
    rows=[]
    for method,d in stats[stats.tier=='core'].groupby('method',sort=False):
        rows.append(dict(method=method,n_descriptor_statistics=len(d),
                         median_sMAPE_percent=d.sMAPE_percent.median(),mean_sMAPE_percent=d.sMAPE_percent.mean(),
                         median_CCC=d.CCC.median(),mean_CCC=d.CCC.mean()))
    return pd.DataFrame(rows)


def perturbations(root):
    pairs=read(root,ERROR,'controlled_error_behavior_pairs.csv')
    rows=[];affected=[]
    for (scenario,severity),d in pairs.groupby(['scenario','severity'],sort=True):
        for descriptor in INDIVIDUAL:
            rows.append(dict(scenario=scenario,severity=severity,descriptor=descriptor,
                             **perturbation_statistics(d['ref_'+descriptor],d['pert_'+descriptor])))
            if scenario=='id_contamination_fraction_tracklets':
                a=d[d.applied.eq(True)]
                affected.append(dict(scenario=scenario,severity=severity,descriptor=descriptor,
                                     **perturbation_statistics(a['ref_'+descriptor],a['pert_'+descriptor])))
    return pd.DataFrame(rows),pd.DataFrame(affected)


def tracking(root):
    matches=read(root,TEST,'tracking_agreement/fast_silver_frame_matches.csv')
    original=read(root,TEST,'tracking_agreement/fast_silver_agreement_per_clip.csv')
    rows=[];clips=[]
    observations={}
    for (clip,tier,method),d in matches.groupby(['clip_id','tier','method'],sort=False):
        baseline=original[(original.clip_id==clip)&(original.tier==tier)&(original.method==method)].iloc[0]
        key=(clip,tier)
        if key not in observations:
            obs=read(root,TEST,f'silver_reference/{tier}/{clip}/silver_observations.csv')
            observations[key]=obs[obs.frame>=baseline.eval_start_frame]
        obs=observations[key]
        # Frozen TEST retains tracklets with >=10 post-burn-in observations.
        sizes=obs.groupby('silver_id').size()
        obs=obs[obs.silver_id.isin(sizes[sizes>=10].index)]
        grouped={sid:g.sort_values('frame') for sid,g in d.groupby('silver_id')}
        local=[]
        for sid,ref in obs.groupby('silver_id'):
            g=grouped.get(sid)
            n=len(g) if g is not None else 0
            if n:
                ids=g.pred_id.to_numpy();counts=g.pred_id.value_counts()
                modes=set(counts[counts==counts.max()].index)
                dominant=next(i for i in ids if i in modes);purity=counts.max()/n
                switches=int(np.count_nonzero((ids[1:]!=ids[:-1]) & (np.diff(g.frame.to_numpy())==1)))
                rmse=float(np.sqrt(np.mean(g.centroid_error_norm**2)))
            else:dominant=purity=rmse=np.nan;switches=0
            coverage=n/len(ref)
            row=dict(clip_id=clip,tier=tier,method=method,silver_id=sid,silver_observations=len(ref),
                     matched_observations=n,coverage=coverage,dominant_pred_id=dominant,identity_purity=purity,
                     silver_id_switches=switches,centroid_rmse_norm=rmse,
                     stable_tracklet=bool(coverage>=.8 and purity>=.95 and switches==0))
            rows.append(row);local.append(row)
        t=pd.DataFrame(local)
        coverage=len(d)/len(obs)
        purity=float((t.identity_purity.fillna(0)*t.matched_observations).sum()/t.matched_observations.sum())
        clips.append(dict(clip_id=clip,tier=tier,method=method,silver_tracklets_eval=len(t),
                          silver_observations_eval=len(obs),matched_silver_observations=len(d),
                          silver_observation_coverage=coverage,weighted_identity_purity=purity,
                          silver_id_switches=int(t.silver_id_switches.sum()),stable_tracklet_rate=t.stable_tracklet.mean(),
                          centroid_nrmse=float(np.sqrt(np.mean(d.centroid_error_norm**2))),
                          silver_association_consistency=2*coverage*purity/(coverage+purity+1e-9)))
    per_clip=pd.DataFrame(clips)
    # Runtime/population/jump diagnostics are retained log fields, not regenerated here.
    derived=set(per_clip.columns)-{'clip_id','tier','method'}
    combined=original.drop(columns=list(derived)).merge(per_clip,on=['clip_id','tier','method'],validate='one_to_one')
    agg=[]
    mean_cols=['silver_observation_coverage','weighted_identity_purity','stable_tracklet_rate','centroid_nrmse',
               'silver_association_consistency','mean_visible_tracks','fraction_exactly_30_visible','max_jump_px']
    sum_cols=['silver_id_switches','frames_over_30_visible','jump_gt50','jump_gt100','jump_gt200']
    for (tier,method),d in combined.groupby(['tier','method']):
        row=dict(tier=tier,method=method,n_clips=len(d))
        for c in mean_cols:row[c+'_mean']=d[c].mean();row[c+'_sd']=d[c].std(ddof=1)
        for c in sum_cols:row[c+'_sum']=d[c].sum()
        agg.append(row)
    return pd.DataFrame(rows),per_clip,pd.DataFrame(agg)


def run(root, output):
    root,output=Path(root),Path(output)
    output.mkdir(parents=True,exist_ok=True)
    tables=output/'tables';tables.mkdir(exist_ok=True)
    report={'python':sys.version,'platform':platform.platform(),'status':'RUNNING','checks':{},
            'scope':'Recalculation from frozen paired descriptors, frame matches and retained logs; no detector inference or training.'}
    def check(name,actual,expected,keys,columns=None):
        report['checks'][name]=compare(actual,expected,keys,columns)
        actual.to_csv(tables/(name+'.csv'),index=False)
        print(name,report['checks'][name],flush=True)
    rows,counts=audit(root/'data/annotated')
    pd.DataFrame(rows).to_csv(tables/'dataset_manifest.csv',index=False)
    report['dataset_counts']={k:{'images':v[0],'instances':v[1]} for k,v in counts.items()}
    test_manifest=read(root,'test_tracking','segmentation/test_image_manifest.csv')
    current=pd.DataFrame(rows);current=current[current.split=='test'].copy();current['session']=current.session.astype(str)
    test_manifest['session']=test_manifest.session.astype(str)
    check('test_image_manifest',current[['session','image','instances']],test_manifest,['session','image'])
    for split,pack,prefix in [('TEST',TEST,'behavioral_fidelity/'),('VALIDATION',VAL,'')]:
        stats=fidelity(root,pack,prefix)
        check(split+'_behavioral_fidelity_statistics',stats,read(root,pack,prefix+'behavioral_fidelity_statistics.csv'),['tier','method','level','descriptor'])
        check(split+'_core_method_behavioral_summary',core_summary(stats),read(root,pack,prefix+'core_method_behavioral_summary.csv'),['method'])
    errors,affected=perturbations(root)
    check('controlled_error_behavior_summary',errors,read(root,ERROR,'controlled_error_behavior_summary.csv'),['scenario','severity','descriptor'])
    affected.to_csv(tables/'identity_contamination_affected_only.csv',index=False)
    per_track,per_clip,agg=tracking(root)
    check('TEST_tracking_per_tracklet',per_track,read(root,TEST,'tracking_agreement/fast_silver_agreement_per_tracklet.csv'),['clip_id','tier','method','silver_id'])
    clip_cols=[c for c in per_clip if c not in ['clip_id','tier','method']]
    check('TEST_tracking_per_clip',per_clip,read(root,TEST,'tracking_agreement/fast_silver_agreement_per_clip.csv'),['clip_id','tier','method'],clip_cols)
    check('TEST_tracking_aggregate',agg,read(root,TEST,'tracking_agreement/fast_silver_agreement_aggregate.csv'),['tier','method'])
    report['status']='PASS'
    (output/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
    return report
