"""Paired classification inference; AP treats all tied scores as one threshold."""
import numpy as np
from scipy.stats import norm

def delong(labels, scores):
    """DeLong AUC vector and paired covariance via positive/negative placements."""
    labels=np.asarray(labels); scores=np.atleast_2d(scores)
    pos=scores[:,labels==1]; neg=scores[:,labels==0]; m=pos.shape[1]; n=neg.shape[1]
    if min(m,n)<2: raise ValueError('DeLong requires >=2 positives and negatives')
    vp=[]; vn=[]
    for p,q in zip(pos,neg):
        sq=np.sort(q); sp=np.sort(p)
        vp.append((np.searchsorted(sq,p,'left')+np.searchsorted(sq,p,'right'))/(2*n))
        vn.append(1-(np.searchsorted(sp,q,'left')+np.searchsorted(sp,q,'right'))/(2*m))
    vp=np.array(vp); vn=np.array(vn)
    return vp.mean(axis=1), np.atleast_2d(np.cov(vp,ddof=1)/m+np.cov(vn,ddof=1)/n)

def delong_difference(aucs,cov,i=0,j=1):
    delta=float(aucs[i]-aucs[j]); variance=float(cov[i,i]+cov[j,j]-2*cov[i,j])
    if variance < -1e-12: raise ValueError('Negative difference variance')
    se=np.sqrt(max(0,variance))
    if se==0: p=1.0 if delta==0 else float(np.finfo(float).tiny); logp=0.0 if delta==0 else -np.inf
    else:
        logp=float(np.log(2)+norm.logsf(abs(delta)/se)); p=float(np.exp(max(logp,np.log(np.finfo(float).tiny))))
    return delta,delta-norm.ppf(.975)*se,delta+norm.ppf(.975)*se,p,logp

def weighted_metrics(labels,prob,weights):
    """Exact AP and GMean for bootstrap multiplicities, without repeated sorting."""
    labels=np.asarray(labels,dtype=np.int64); prob=np.asarray(prob); w=np.atleast_2d(weights)
    positive=w[:,labels==1].sum(axis=1); negative=w[:,labels==0].sum(axis=1)
    if (positive==0).any() or (negative==0).any(): raise ValueError('Single-class resample')
    tp=w[:,(labels==1)&(prob>.5)].sum(axis=1); tn=w[:,(labels==0)&(prob<=.5)].sum(axis=1)
    gm=np.sqrt((tp/positive)*(tn/negative))
    order=np.argsort(-prob,kind='stable'); ends=np.flatnonzero(np.r_[prob[order][1:]!=prob[order][:-1],True])
    ordered=w[:,order]; cumulative=np.cumsum(ordered,axis=1)[:,ends]
    ctp=np.cumsum(ordered*labels[order],axis=1)[:,ends]
    precision=np.divide(ctp,cumulative,out=np.zeros_like(ctp,dtype=float),where=cumulative!=0)
    increments=np.diff(ctp,axis=1,prepend=np.zeros((len(w),1),dtype=ctp.dtype))
    ap=np.sum(increments*precision,axis=1)/positive
    return gm,ap

def bootstrap_weights(labels,rng,count,patient_ids=None):
    labels=np.asarray(labels); n=len(labels)
    if patient_ids is not None:
        _,inverse=np.unique(patient_ids,return_inverse=True); k=inverse.max()+1
        # Each sampled patient contributes every one of their records.
        weights=rng.multinomial(k,np.full(k,1/k),size=count)[:,inverse]
        return weights.astype(np.int32)
    weights=np.zeros((count,n),dtype=np.int32)
    for c in (0,1):
        mask=labels==c; k=int(mask.sum())
        weights[:,mask]=rng.multinomial(k,np.full(k,1/k),size=count)
    return weights

def bootstrap_difference(delta,draws):
    draws=np.asarray(draws); ci=np.quantile(draws,[.025,.975],method='linear')
    # Approximate null distribution by centering bootstrap estimation errors.
    extreme=int(np.count_nonzero(np.abs(draws-delta)>=abs(delta)))
    p=(extreme+1)/(len(draws)+1)
    return float(ci[0]),float(ci[1]),float(p),extreme

def holm(pvalues):
    p=np.asarray(pvalues,dtype=float)
    if not np.isfinite(p).all() or ((p<0)|(p>1)).any(): raise ValueError('Invalid p values')
    order=np.argsort(p,kind='stable'); adjusted=np.minimum(1,np.maximum.accumulate(p[order]*(len(p)-np.arange(len(p)))))
    result=np.empty_like(p); result[order]=adjusted; return result

def stars(p):
    return '***' if p<.001 else '**' if p<.01 else '*' if p<.05 else 'ns'
