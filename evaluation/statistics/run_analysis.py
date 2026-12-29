"""Paired classification statistics for the main model and ablations."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from evaluation.statistics.statistics_core import (
    delong, delong_difference, weighted_metrics, bootstrap_weights,
    bootstrap_difference, holm, stars,
)
from models.loading import ABLATIONS

OUT = None
B = 10000
MODES = ['mean_42_43_44', 'seed42', 'seed43', 'seed44']


def prepare(path):
    """Align paired predictions by record ID without changing labels or probabilities."""
    frame = pd.read_csv(path, dtype={'record_id': str, 'patient_id': str},
                        float_precision='round_trip')
    required = {'dataset', 'model', 'seed', 'record_id', 'y_true', 'y_prob'}
    if not required.issubset(frame.columns):
        raise ValueError(f'Required columns: {sorted(required)}')
    if frame.empty or frame[list(required)].isna().any().any():
        raise ValueError('Predictions must be nonempty and contain no missing required values')
    if not frame['dataset'].isin(['CTG-H1', 'CTG-H2', 'CTG-H3']).all():
        raise ValueError('Dataset names must be CTG-H1, CTG-H2, or CTG-H3')
    if not frame['seed'].isin([42, 43, 44]).all():
        raise ValueError('Seeds must be 42, 43, and 44')
    if not frame['model'].isin({'ExplainableCTGClassifier', *ABLATIONS}).all():
        raise ValueError('Only the main model and included ablations are supported')
    if frame.duplicated(['dataset', 'model', 'seed', 'record_id']).any():
        raise ValueError('Duplicate dataset/model/seed/record keys')
    if not frame.y_true.isin([0, 1]).all() or not frame.y_prob.between(0, 1).all():
        raise ValueError('Labels must be binary and probabilities finite in [0, 1]')
    aligned, audits = {}, []
    for dataset, group in frame.groupby('dataset', sort=True):
        names = ['ExplainableCTGClassifier'] + sorted(set(group.model) - {'ExplainableCTGClassifier'})
        if 'ExplainableCTGClassifier' not in set(group.model) or len(names) < 2:
            raise ValueError(f'{dataset}: provide the main model and at least one ablation')
        ref = group[(group.model == names[0]) & (group.seed == 42)].set_index('record_id').sort_index()
        ids, y = ref.index.to_numpy(dtype=str), ref.y_true.to_numpy(dtype=np.int64)
        if len(y) == 0 or min(np.count_nonzero(y == 0), np.count_nonzero(y == 1)) < 2:
            raise ValueError(f'{dataset}: each class requires at least two paired records')
        patients = None
        if 'patient_id' in group:
            if group.patient_id.isna().any():
                raise ValueError('Patient identifiers must be complete when supplied')
            if ref.patient_id.duplicated().any():
                raise ValueError('Repeated patients require clustered inference, which this entry point does not implement')
        scores = np.empty((3, len(names), len(ids)))
        for si, seed in enumerate([42, 43, 44]):
            for mi, name in enumerate(names):
                records = group[(group.model == name) & (group.seed == seed)].set_index('record_id')
                if set(records.index) != set(ids):
                    raise ValueError(f'{dataset}/{name}/{seed}: record IDs differ')
                records = records.loc[ids]
                np.testing.assert_array_equal(records.y_true, y)
                if 'patient_id' in group:
                    np.testing.assert_array_equal(records.patient_id, ref.patient_id)
                scores[si, mi] = records.y_prob
                audits.append(dict(dataset=dataset, model=name, seed=seed, n=len(ids),
                                   sampling_unit='record', ids_match=True, labels_match=True))
        aligned[dataset] = dict(ids=ids, labels=y, scores=scores, models=np.array(names),
                                groups=np.array(['Reference'] + ['Ablation'] * (len(names) - 1)),
                                display_models=np.array(names))
    OUT.mkdir(parents=True, exist_ok=False)
    for dataset, arrays in aligned.items():
        np.savez_compressed(OUT / f'{dataset}_aligned.npz', **arrays)
    pd.DataFrame(audits).to_csv(OUT / 'alignment_audit.csv', index=False)
    return [int(name[-1]) for name in sorted(aligned)]


def table(frame, path):
    """Write numerical results without manuscript formatting."""
    frame.to_csv(path.with_suffix('.csv'), index=False, float_format='%.17g')


def analyze(batch):
    start=time.time(); dataset=f'CTG-H{batch}'
    with np.load(OUT/f'{dataset}_aligned.npz') as data:
        y=data['labels']; seeds=data['scores']; models=data['models']; groups=data['groups']; display=data['display_models']; patients=data['patient_ids'] if 'patient_ids' in data else None
    if patients is not None:raise ValueError('Repeated patients require a clustered AUROC strategy; ordinary DeLong is not supported for these inputs.')
    scores=np.concatenate([seeds.mean(axis=0)[None],seeds],axis=0)
    points=np.empty((4,len(models),3)); auc_data=[]
    for mi in range(4):
        auc,cov=delong(y,scores[mi]); auc_data.append((auc,cov))
        for j,p in enumerate(scores[mi]):
            gm,ap=weighted_metrics(y,p,np.ones((1,len(y)),dtype=np.int32))
            points[mi,j]=[roc_auc_score(y,p),gm[0],average_precision_score(y,p)]
            np.testing.assert_allclose([auc[j],ap[0]],[points[mi,j,0],points[mi,j,2]],atol=1e-12,rtol=0)
    boot=np.empty((4,len(models),B,2)); rng=np.random.default_rng(2026+batch)
    for begin in range(0,B,128):
        end=min(B,begin+128); w=bootstrap_weights(y,rng,end-begin,patients)
        for mode in range(4):
            for j,p in enumerate(scores[mode]):
                gm,ap=weighted_metrics(y,p,w); boot[mode,j,begin:end,0]=gm; boot[mode,j,begin:end,1]=ap
        if begin%1280==0:print(dataset,'BOOTSTRAP',end,'/',B,flush=True)
    np.savez_compressed(OUT/f'{dataset}_bootstrap_distributions.npz',values=boot,metrics=np.array(['G-Mean','AUPRC']),modes=np.array(MODES),models=models,seed=2026+batch)
    results=[]
    for mode,label in enumerate(MODES):
        auc,cov=auc_data[mode]
        for j in range(1,len(models)):
            for k,metric in enumerate(['AUROC','G-Mean','AUPRC']):
                delta=float(points[mode,0,k]-points[mode,j,k]); extreme=None; logp=None
                if k==0:
                    dd,low,high,p,logp=delong_difference(auc,cov,0,j); assert abs(dd-delta)<1e-12
                    method='paired two-sided DeLong'; ci='DeLong normal'; nboot=0
                else:
                    low,high,p,extreme=bootstrap_difference(delta,boot[mode,0,:,k-1]-boot[mode,j,:,k-1]); method='paired stratified record bootstrap; two-sided centered-null';ci='percentile';nboot=B
                results.append(dict(dataset=dataset,analysis_mode=label,experiment_group=groups[j],reference_model='PhysioDeepCTG',model=models[j],display_model=display[j],metric=metric,n=len(y),n_positive=int(y.sum()),reference_value=points[mode,0,k],comparator_value=points[mode,j,k],delta=delta,ci_low=low,ci_high=high,p_raw=p,p_raw_log=logp,bootstrap_extreme_count=extreme,bootstrap_replicates=nboot,bootstrap_rng_seed=2026+batch,sampling_unit='record',test_method=method,ci_method=ci,threshold=0.5,threshold_comparison='>'))
    result=pd.DataFrame(results)
    for _,ix in result.groupby(['analysis_mode','experiment_group','metric']).groups.items():
        result.loc[ix,'p_holm']=holm(result.loc[ix,'p_raw']); result.loc[ix,'holm_family_size']=len(ix)
    result['significance']=result.p_holm.map(stars)
    result['holm_family_size']=result.holm_family_size.astype(int)
    for mode in MODES:
        sub=result[result.analysis_mode==mode]
        target=OUT/('main' if mode==MODES[0] else Path('supplementary')/mode.replace('seed','seed_'))
        target.mkdir(parents=True,exist_ok=True); table(sub,target/dataset)
    result.to_csv(OUT/f'{dataset}_all_results.csv',index=False,float_format='%.17g')
    print(dataset,'COMPLETE',round(time.time()-start,1),'seconds',flush=True)
    return dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', type=Path, required=True,
                        help='CSV with dataset, model, seed, record_id, y_true, and y_prob columns.')
    parser.add_argument('--output_dir', type=Path, required=True,
                        help='New directory for paired statistical results.')
    args = parser.parse_args()
    global OUT
    OUT = args.output_dir
    batches = prepare(args.predictions)
    protocol = {
        'seeds': [42, 43, 44], 'bootstrap_replicates': B,
        'bootstrap_seed_rule': '2026 + hospital index',
        'analysis_modes': MODES,
        'mean_mode': 'Average probabilities per record across three seeds before computing metrics; this is an ensemble analysis.',
        'seed_modes': 'Compute paired differences separately for each training seed.',
        'threshold': 0.5, 'comparison': '>',
        'auroc': 'Paired two-sided DeLong with normal difference confidence intervals.',
        'gmean_auprc': 'Paired class-stratified record bootstrap with centered-null two-sided p values and percentile confidence intervals.',
        'holm_family': 'dataset x analysis mode x experiment group x metric',
        'sampling_unit': 'record',
        'independence': 'Independent records are required; repeated patients are not supported by this entry point.',
    }
    (OUT / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    for batch in batches:
        analyze(batch)
    print(f'Results saved to {OUT}')


if __name__ == '__main__':
    main()
