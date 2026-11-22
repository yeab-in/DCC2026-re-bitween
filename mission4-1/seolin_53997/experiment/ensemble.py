"""Compare fixed-0.5 ensembles of complementary backbones. Gold is used only for dev selection."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
import torch
from turn_model import loadmeta,score,report,pass_gate,digest

# Indices 0..10 are fixed by the audited archive manifest. Each recipe is a convex combination.
SOURCES={f'm{i}':([i],[1.]) for i in range(11)}
SOURCES.update({
 'PR14':([0,1,2,3,4],[.5,3/14,2/14,1/14,1/14]),
 'retrieval':([2,3],[.5,.5]),'non_PR16':([2,3,4],[1/3]*3),
 'old_checkpoints':([0,1],[.7,.3]),'independent_ko':([5,6,7,8],[.25]*4),
 'semantic_and_llm':([0,2,3],[.5,.25,.25])})
def load(s):
    m=json.loads(Path(s+'_manifest.json').read_text())
    assert all(digest(n)==h for n,h in m['files'].items())
    return loadmeta(s),np.load(s+'_anchor.npy'),np.stack([np.load(s+'_m%d.npz'%i)['p'] for i in range(len(m['models']))])
def make(previous,bank,policy):
    cols=[]
    for k,(source,share) in enumerate(policy):
        if not share:cols.append(previous[...,k]);continue
        ix,coef=SOURCES[source]
        p=sum(c*bank[i,...,k].astype(np.float64) for i,c in zip(ix,coef))
        cols.append((1.-share)*previous[...,k]+share*p)
    return np.stack(cols,axis=-1)
def gh(x):return int.from_bytes(hashlib.sha256(('member-selection:'+str(x)).encode()).digest()[:4],'big')
def lookup_gpu(m,p,bank):
    # Precompute per-call utility for each single-column replacement without any held-out outcome.
    ix=np.flatnonzero(m['partition']==0);off=m['offsets'];length=np.diff(off)[ix]
    orig=np.concatenate([np.arange(off[i],off[i+1]) for i in ix]);starts=np.r_[0,np.cumsum(length)]
    y=torch.tensor(np.repeat(m['y'][ix].astype(bool),length,0),device='cuda')
    inc=torch.tensor(p[orig],device='cuda');base=inc>=.5
    union=(base|y).sum(1);hits=(base&y).sum(1)
    before=torch.where(union>0,hits/union.clamp_min(1),1.)
    bg=torch.tensor(bank[:,orig,:],device='cuda',dtype=torch.float64)
    def calls(a):
        return np.add.reduceat(a.cpu().numpy().astype(np.float64),starts[:-1],axis=0)/length.reshape((-1,)+(1,)*(a.ndim-1))
    entries=[('m0',0.)];gains=[np.zeros((len(ix),9))];overall=[np.zeros(len(ix))]
    for key,(ids,coeff) in SOURCES.items():
        branch=sum(float(w)*bg[i] for i,w in zip(ids,coeff))
        for alpha in (.08,.18,.32,.50):
            f=((1-alpha)*inc+alpha*branch)>=.5
            h=hits[:,None]+(f&y).to(torch.int8)-(base&y).to(torch.int8)
            u=union[:,None]+(f|y).to(torch.int8)-(base|y).to(torch.int8)
            gains.append(calls(torch.where(u>0,h/u.clamp_min(1),1.)-before[:,None]))
            ua=(f|y).sum(1);overall.append(calls(torch.where(ua>0,(f&y).sum(1)/ua.clamp_min(1),1.)-before))
            entries.append((key,alpha))
    return ix,entries,np.stack(gains),np.stack(overall)
def best_gain(samples):
    # Lower one-standard-error estimate of the paired gain, discouraging rare lucky flips.
    return samples.mean(1)-samples.std(1,ddof=1)/np.sqrt(samples.shape[1])
def policies(m,p,B):
    ix,entries,gs,overall=lookup_gpu(m,p,B);block=np.array([gh(g)%6 for g in m['groups'][ix]])
    baseline=entries[0];pool={}
    g=entries[int(best_gain(overall).argmax())]
    pool['global']=[g]*9
    names=list(SOURCES)
    # Bag the per-class library selection across six leave-one-group-block-out fits.
    # Vote only on model identity, then shrink the share; all parameters are predeclared.
    for strength in (.55,1.):
        pol=[]
        for j in range(9):
            votes=[]
            for h in range(6):
                eligible=block!=h
                merit=best_gain(gs[:,eligible,j]);votes.append(entries[int(merit.argmax())])
            supported=[]
            for name in names:
                a=[s for n,s in votes if n==name and s>0]
                if len(a)>=3:supported.append((len(a),float(np.mean(a)),name))
            if supported:
                _,s,name=max(supported);pol.append((name,strength*s))
            else:pol.append(baseline)
        pool['stable_'+str(strength)]=pol
    for fraction in (.5,1.):
        pol=[]
        for j in range(9):
            samples=gs[:,:,j]
            merit=best_gain(samples)
            consistency=np.stack([samples[:,block==i].mean(1) for i in range(6)])
            merit=np.where((consistency>0).sum(0)>=4,merit,0)
            key,w=entries[int(merit.argmax())];pol.append((key,w*fraction))
        pool['paired_'+str(fraction)]=pol
    # Include simple global mixes as references without searching the audit fold.
    for name in ('PR14','non_PR16','semantic_and_llm','retrieval'):
        for a in (.12,.25):pool[name+str(a)]=[(name,a)]*9
    return pool
def main():
    assert 'L4' in torch.cuda.get_device_name()
    if sys.argv[1]=='validation':
        decision=json.loads(Path('decision.json').read_text());assert decision['selection']['passed']
        d,p,B=load('validation');assert 'y' not in d
        np.save('member_validation.npy',make(p,B,decision['selection']['config']))
        return
    m,p,B=load('dev');pool=policies(m,p,B);old,_=score(m,p);regions=m['partition']
    prior=json.loads(Path('dev_manifest.json').read_text());assert len(prior['models'])==11
    summary=[];rank=[]
    for name,pol in pool.items():
        q=make(p,B,pol);a,_=score(m,q);g=a-old
        # Pick with fit and select only; reserve the third fixed partition until the choice is frozen.
        g0=float(g[regions==0].mean());g1=float(g[regions==1].mean())
        merit=min(g0,g1)+.15*(g0+g1)
        rank.append(merit);summary.append(dict(name=name,fit=g0,select=g1,config=pol))
    i=int(np.argmax(rank));choice=summary[i]
    Path('pre_audit.json').write_text(json.dumps(choice,indent=2))
    q=make(p,B,choice['config']);r=report(m,p,q);ok=pass_gate(r)
    decision=dict(name='member',selection=dict(dev=r,config=choice['config'],method=choice['name'],threshold=.5,passed=bool(ok)),
           dev_prescreen=summary,model_names=prior['models'],preaudit_sha256=digest('pre_audit.json'),code_sha256=digest(__file__))
    Path('decision.json').write_text(json.dumps(decision,indent=2))
    print('dev',choice['name'],r,ok,flush=True)
    if ok:np.save('member_dev.npy',q)
if __name__=='__main__':main()
