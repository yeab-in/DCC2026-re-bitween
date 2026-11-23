"""Mix immutable text checkpoints from two generations and the refit-capable parent."""
from pathlib import Path
import json,sys
import numpy as np
from ensemble import load,gh
from robust import lookup,predict
from turn_model import score,report,pass_gate,digest
def extra(split):
    spec=json.loads(Path(split+'_snapshots.json').read_text())
    assert all(digest(n)==h for n,h in spec['files'].items())
    return np.stack([np.load(split+'_snapshot%d.npz'%i)['p'] for i in range(5)])
def library(p,B,S):
    # Every auxiliary probability is from the same observed training-only checkpoint in dev and final inference.
    q25=(B[0].astype('float64')+S[0])/2.;klue=(B[1].astype('float64')+S[2])/2.
    dec=(2*q25+S[1])/3;enc=(klue+S[3])/2;text=(3*dec+2*enc)/5
    orig=(S.astype('float64').sum(0)+S[0])/6
    novel=(B[2].astype('float64')+B[3]+B[4])/3
    def agree(a,b):
        da=a-p;db=b-p
        return p+np.where(da*db>0,np.sign(da)*np.minimum(abs(da),abs(db)),0)
    return [p,orig,(2*q25+S[1]+klue+S[3]+S[4])/6.,text,dec,enc,q25,S[1],klue,
      (text+novel)/2.,(text*2+novel+S[4])/4.,agree(dec,enc),agree(text,novel),agree(q25,B[0]),agree(klue,B[1]),
      agree(S[1],S[0]),agree(dec,B[3]),agree(text,B[9]),(dec+S[4])/2,agree(orig,novel)]
def frozen_predict(cfg,split):
    # Full-array and single-prefix callers can pass the five original snapshots alongside the other sources.
    return lambda p,b:predict(library(p,b[:11],b[11:]),np.array(cfg['w']))
def main():
    if sys.argv[-1]=='validation':
        f=json.loads(Path('snapshot_decision.json').read_text())['selection'];assert f['passed']
        m,p,B=load('validation');assert 'y' not in m
        np.save('snapshot_validation.npy',predict(library(p,B,extra('validation')),np.array(f['config']['w'])));return
    m,p,B=load('dev');vs=library(p,B,extra('dev'))
    h=np.array([gh('snapshot-lock:'+str(g)) for g in m['groups']]);sel=h%3!=0;ids=np.where(sel)[0];sub=(h[ids]//3)%7;fold=m['partition'][ids]
    G,coords=lookup(m,p,vs,ids);bag=[]
    for omit in range(7):
        loc=sub!=omit;means=np.stack([G[:,loc&(fold==k)].mean(1) for k in range(3)])
        merit=.65*means.min(0)+.35*means.mean(0)
        w=np.zeros((9,len(vs)))
        for j in range(9):
            best={}
            for k in np.argsort(-merit[:,j]):
                if merit[k,j]<=0 or np.sum(means[:,k,j]>0)<3:continue
                src,a=coords[k];best.setdefault(src,k)
            picks=list(best.values())[:3]
            if not picks:w[j,0]=1.;continue
            for k in picks:
                src,a=coords[k];w[j,0]+=(1-a)/len(picks);w[j,src]+=a/len(picks)
        bag.append(w)
    w=np.mean(bag,0);cfg=dict(w=w.tolist());Path('snapshot_pre_audit.json').write_text(json.dumps(cfg))
    q=predict(vs,w);r=report(m,p,q);delta=score(m,q)[0]-score(m,p)[0]
    held=[float(delta[(~sel)&(m['partition']==k)].mean()) for k in range(3)]
    ok=pass_gate(r) and delta[~sel].mean()>0
    dec=dict(name='snapshot',selection=dict(passed=bool(ok),threshold=.5,config=cfg,dev=r),
        held=held,held_mean=float(delta[~sel].mean()),source_sha=digest(__file__),preaudit_sha=digest('snapshot_pre_audit.json'))
    Path('snapshot_decision.json').write_text(json.dumps(dec,indent=2));print('snapshot',r,held,ok,flush=True)
    if ok:np.save('snapshot_dev.npy',q)
if __name__=='__main__':main()
