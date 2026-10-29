"""Official-equivalent scores and causal stopping-policy search helpers."""
import numpy as np
from text_features import CLASSES

def score41(cache, threshold):
    p = cache['probabilities'] >= threshold
    offsets = cache['offsets']; lengths = np.diff(offsets)
    gold = np.repeat(cache['gold'].astype(bool), lengths, axis=0)
    union = (p | gold).sum(axis=1); intersection = (p & gold).sum(axis=1)
    moments = np.divide(intersection, union, out=np.ones(len(union)), where=union>0)
    return float(np.mean(np.add.reduceat(moments, offsets[:-1]) / lengths))


def halt_indices(cache, threshold, policy):
    """First qualifying observed prefix. Length is used only for end-of-stream fallback."""
    chosen=[]
    for a,b in zip(cache['offsets'][:-1],cache['offsets'][1:]):
        p=cache['probabilities'][a:b]; n=len(p); kind=policy['kind']
        if kind=='end':
            local=n-1
        elif kind=='fixed':
            local=min(policy['step'],n)-1
        else:
            pred=p >= threshold
            qualifies=(p.max(axis=1)>=policy['confidence']) & pred.any(axis=1)
            qualifies[:policy.get('min_step',5)-1]=False
            if kind=='stable':
                same=np.r_[False,np.all(pred[1:]==pred[:-1],axis=1)]
                streak=0
                for i,match in enumerate(same):
                    streak=streak+1 if match else 1
                    qualifies[i] &= streak>=policy['patience']
            elif kind!='confidence':
                raise ValueError(kind)
            hits=np.flatnonzero(qualifies);local=int(hits[0]) if len(hits) else n-1
        chosen.append(a+local)
    return np.array(chosen,dtype=np.int64)


def score42(cache, threshold, policy):
    idx=halt_indices(cache,threshold,policy)
    predicted=cache['probabilities'][idx]>=threshold; gold=cache['gold'].astype(bool)
    tp=(predicted & gold).sum(axis=0); fp=(predicted & ~gold).sum(axis=0); fn=(~predicted & gold).sum(axis=0)
    den=2*tp+fp+fn; active=den>0
    f1=np.divide(2*tp,den,out=np.zeros(len(CLASSES)),where=active)
    macro=float(f1[active].mean()) if active.any() else 0.0
    steps=idx-cache['offsets'][:-1]+1; lengths=np.diff(cache['offsets'])
    early=0.5+0.5*np.maximum(0,1-np.maximum(steps,5)/lengths)
    return dict(score=macro*float(early.mean()),macro_f1=macro,mean_earliness=float(early.mean()),
                mean_halt_step=float(steps.mean()),policy=policy,threshold=threshold)
