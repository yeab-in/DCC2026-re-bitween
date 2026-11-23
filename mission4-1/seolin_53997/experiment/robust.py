"""Group-balanced selection of outside-model votes with an untouched third audit block."""
import sys,json
from pathlib import Path
import numpy as np
import torch
from ensemble import load,gh
from turn_model import score,report,pass_gate,digest
def features(B,p):
    def mean(ids):return np.mean(B[ids],axis=0,dtype=np.float64)
    e,b,d=(B[i].astype('float64') for i in (2,3,4))
    novel=mean([2,3,4]);text=mean([0,1]);ro=B[9]
    def corroborate(proposal,*others):
        # Soft consensus: a correction can extend at most as far as the second supporting family.
        votes=np.stack([(q-p) for q in others])
        direction=proposal-p
        aligned=np.maximum(0,np.sign(direction)[None]*votes)
        extent=np.sort(aligned,axis=0)[len(others)//2]
        return p+np.sign(direction)*np.minimum(abs(direction),extent)
    return [p]+[B[i] for i in range(len(B))]+[novel,np.median(B[[2,3,4]],axis=0),text,
          .5*text+.5*novel,corroborate(novel,text,ro,e,b,d),
          corroborate(text,novel,ro,e,b,d),corroborate(b,e,d,text),corroborate(e,b,d,text),
          mean([2,3,4,5,6,7,8]),mean([0,1,2,3,4])]
def lookup(m,p,views,ids):
    o=m['offsets'];l=np.diff(o)[ids];rows=np.concatenate([np.arange(o[i],o[i+1]) for i in ids]);start=np.r_[0,np.cumsum(l)]
    y=torch.tensor(np.repeat(m['y'][ids].astype(bool),l,0),device='cuda');inc=torch.tensor(p[rows],device='cuda');ref=inc>=.5
    u=(y|ref).sum(1);h=(y&ref).sum(1);base=h/u.clamp_min(1)
    out=[];coords=[]
    for source,vv in enumerate(views):
        v=torch.tensor(vv[rows],device='cuda')
        for share in ([0.] if source==0 else [.08,.18,.32,.50]):
            f=((1.-share)*inc+share*v)>=.5
            s=(h[:,None]+(f&y).to(torch.int8)-(ref&y).to(torch.int8))/(u[:,None]+(f|y).to(torch.int8)-(ref|y).to(torch.int8)).clamp_min(1)
            out.append(np.add.reduceat((s-base[:,None]).cpu().numpy().astype(np.float64),start[:-1],axis=0)/l[:,None])
            coords.append((source,share))
    return np.stack(out),coords
def policies(m,p,vs):
    ix=np.where(m['partition']<2)[0];fold=m['partition'][ix];h=np.array([gh(g)%8 for g in m['groups'][ix]])
    gain,coords=lookup(m,p,vs,ix);cs=len(vs);pol={}
    for cautious in (0.,.65):
        bag=[]
        for omit in range(8):
            scores=[];means=[]
            for part in (0,1):
                msk=(fold==part)&(h!=omit);g=gain[:,msk]
                mu=g.mean(1);scores.append(mu-cautious*g.std(1)/np.sqrt(msk.sum()));means.append(mu)
            merit=.80*np.minimum(*scores)+.20*np.mean(scores,axis=0)
            choice=np.argmax(merit,axis=0);weights=np.zeros((9,cs))
            for k,ci in enumerate(choice):
                s,w=coords[ci];weights[k,0]=1-w;weights[k,s]+=w
            bag.append(weights)
        for shrink in (.55,.85):
            w=np.mean(bag,axis=0)*shrink;w[:,0]+=1-shrink
            pol[f'balanced_{cautious}_{shrink}']=w
    return pol
def predict(vs,w):
    assert np.all(w>=0) and np.allclose(w.sum(1),1)
    return sum(v*w[:,j] for j,v in enumerate(vs) if np.any(w[:,j]))
def main():
    if sys.argv[-1]=='validation':
        f=json.loads(Path('balanced_decision.json').read_text());assert f['selection']['passed']
        m,p,B=load('validation');assert 'y' not in m
        np.save('balanced_validation.npy',predict(features(B,p),np.array(f['selection']['config'])));return
    m,p,B=load('dev');vs=features(B,p);pol=policies(m,p,vs);base=score(m,p)[0];ranks={}
    for name,w in pol.items():
        d=score(m,predict(vs,w))[0]-base
        rank=[float(d[m['partition']==k].mean()) for k in (0,1)];ranks[name]=rank
    chosen=max(ranks,key=lambda n:min(ranks[n])+.1*sum(ranks[n]));w=pol[chosen]
    pre=dict(name=chosen,config=w.tolist(),ranks=ranks);Path('balanced_pre_audit.json').write_text(json.dumps(pre))
    q=predict(vs,w);r=report(m,p,q);ok=pass_gate(r)
    dec=dict(name='balanced',selection=dict(passed=bool(ok),threshold=.5,dev=r,method=chosen,config=w.tolist()),
       code_sha256=digest(__file__),preaudit_sha256=digest('balanced_pre_audit.json'))
    Path('balanced_decision.json').write_text(json.dumps(dec,indent=2))
    print('dev',chosen,r,ok,flush=True)
    if ok:np.save('balanced_dev.npy',q)
if __name__=='__main__':main()
