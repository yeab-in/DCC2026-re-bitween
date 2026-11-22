import hashlib,json,sys
from pathlib import Path
import numpy as np
def adjust(p,d,z,h,role,offsets):
    rows=np.arange(len(p));start=np.repeat(offsets[:-1],np.diff(offsets));age=np.zeros(len(p))
    for a,b in zip(offsets[:-1],offsets[1:]):
        caller=np.flatnonzero(role[a:b]==1)
        observed=caller[[k for k in (0,1,4) if k<len(caller)]]
        seen=np.maximum.accumulate(np.where(np.isin(np.arange(b-a),observed),np.arange(b-a),-100))
        age[a:b]=np.arange(b-a)-seen
    direction=np.sign(d);support=np.clip(4*(h-p)*direction,0,1);raw=np.clip(d,-1.8,1.8)*np.exp(-abs(z)/3)
    return [raw*np.exp(-age[:,None]/half)*s for half in (3,12,60) for s in (1,support)]
def blend(p,a,c):
    l=np.log(p.clip(1e-5,1-1e-5)/(1-p.clip(1e-5,1-1e-5)))
    return 1/(1+np.exp(-(l+sum(v*np.array(c)[:,i] for i,v in enumerate(a)))))
if __name__=='__main__':
    from turn_model import report,score
    m=dict(np.load('../../turn_reliability_1120/dev_meta.npz'));p=np.load('../adjudicate/adjudicate_dev.npy');d=np.load('../wavlm1121/wave_expert_dev_delta.npy');z=np.load('../../set_evidence_1120/teacher_dev.npy');h=np.load('../dev_snapshot4.npz')['p']
    a=adjust(p,d,z,h,np.load('../context_dev.npz')['role'],m['offsets']);old=score(m,p)[0];fold=m['partition']
    cfg=np.zeros((9,len(a)));base=p>=.5;y=np.repeat(m['y'].astype(bool),np.diff(m['offsets']),0);H=(base&y).sum(1);U=(base|y).sum(1)
    for k in range(9):
        best=0
        for i,v in enumerate(a):
            for w in (.12,.32,.60):
                bit=(np.log(p[:,k].clip(1e-5,1-1e-5)/(1-p[:,k].clip(1e-5,1-1e-5)))+w*v[:,k])>=0
                change=bit.astype(int)-base[:,k];r=(H+change*y[:,k])/(U+change*(~y[:,k])).clip(1)
                delta=np.add.reduceat(r,m['offsets'][:-1])/np.diff(m['offsets'])-old
                merit=min(delta[fold==g].mean() for g in (0,1))
                if merit>best:best=merit;cfg[k]=0;cfg[k,i]=w
    Path('locked.json').write_text(json.dumps(cfg.tolist()));rep=report(m,p,blend(p,a,cfg));print(rep);Path('dev.json').write_text(json.dumps(rep,indent=2))
