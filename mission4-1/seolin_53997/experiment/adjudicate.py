"""Use the small trained language reader only to resolve disagreements inside an existing family."""
from pathlib import Path
import json,sys,numpy as np
from turn_model import report,score,pass_gate,digest
from ensemble import load,gh
from snapshot import extra
def opinions(p,S,rb,q,c):
    raw=(S.astype('float64').sum(0)+S[0])/6
    shifts=[]
    for a,b,wa,wb,unrelated in [(0,1,2,1,(S[2]+S[3])*.5),(2,3,1,1,(2*S[0]+S[1])/3)]:
        x=S[a].astype(float);y=S[b].astype(float);delta=x-y
        center=(wa*x+wb*y)/(wa+wb)
        # The new query reader nominates one member; an independent family must support it.
        rank=np.sign((q-center)*delta)
        w=np.abs(q-center)*2
        concordance=np.mean(np.stack([np.maximum(0.,(u-center)*np.sign(q-center)) for u in (rb,c,unrelated)]),axis=0)
        agree=(x>=.5)!=(y>=.5)
        continuous=np.clip(abs(delta)*2,0,1)
        for direction in (0,1,-1):
            support=np.clip(w+concordance*2.,0,1)*np.clip(4*concordance,0,1)
            if direction: support=support*(rank==direction)
            preferred=np.where(rank>0,x,y)
            proposal=(preferred-center)*(wa+wb)/6
            shifts.extend([proposal*support*agree,proposal*support*continuous])
    return np.stack(shifts)
def apply(p,d,c):return np.clip(p+np.einsum('knc,ck->nc',d,np.asarray(c)),0,1)
def main():
    name='adjudicate';s=sys.argv[1];m,p,B=load(s);S=extra(s) if s=='dev' else np.load('released_validation.npz')['p']
    q=np.load('query_'+s+'_votes.npy');chief=np.load('chief_'+s+'_votes.npy');d=opinions(p,S,B[9],q,chief)
    if s=='validation':
        j=json.loads(Path(name+'_decision.json').read_text());assert j['selection']['passed'] and 'y' not in m
        np.save(name+'_validation.npy',apply(p,d,j['selection']['config']));return
    from robust import lookup
    h=np.array([gh('arbitrate-qwen:'+str(v)) for v in m['groups']]);I=np.flatnonzero(h%3!=0);f=m['partition'][I];block=(h[I]//3)%5
    alts=[p]+[np.clip(p+v,0,1) for v in d];G,coords=lookup(m,p,alts,I);bag=[]
    for omit in range(5):
        use=block!=omit
        mu=np.stack([G[:,use&(f==k)].mean(1) for k in range(3)]);quality=mu.min(0)*.65+mu.mean(0)*.35;w=np.zeros((9,len(d)))
        for j in range(9):
            good=np.where(mu[:,:,j].min(0)>0)[0];families={}
            for i in sorted(good,key=lambda i:-quality[i,j]):
                mode,share=coords[i]
                if mode:families.setdefault((mode-1)//6,(mode-1,share))
            for mode,share in families.values():w[j,mode]=share
        bag.append(w)
    c=np.mean(bag,axis=0).tolist();Path(name+'_pre_audit.json').write_text(json.dumps(c))
    pred=apply(p,d,c);r=report(m,p,pred);delta=score(m,pred)[0]-score(m,p)[0]
    held=float(delta[h%3==0].mean())
    rec=dict(name=name,selection=dict(passed=bool(pass_gate(r)),threshold=.5,config=c,dev=r),held=held,query=digest('query.pt'),chief=digest('chief.pt'),code_sha=digest(__file__),preaudit_sha=digest(name+'_pre_audit.json'))
    Path(name+'_decision.json').write_text(json.dumps(rec,indent=2));print(name,r,held,rec['selection']['passed'],flush=True)
    if rec['selection']['passed']:np.save(name+'_dev.npy',pred)
if __name__=='__main__':main()
