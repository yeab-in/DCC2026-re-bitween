"""Replicated Training-call evidence, with separate roles and question/answer features."""
import gzip
import json
import re
import zlib
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from set_evidence import Calls, ROOT, ANCHOR, time_values, evaluate, logit
from fit import metrics
from set_utility import expected_score

D=131072
@lru_cache(maxsize=260000)
def hashed(s):
    return zlib.crc32(s.encode('utf-8'))%(D-1)+1

@lru_cache(maxsize=120000)
def pieces(line):
    words=re.findall('[가-힣]+',line)
    out=set()
    for w in words:
        out.add(hashed('w/'+w))
        padded='^'+w+'$'
        for n in (2,3,4):
            out.update(hashed('c/'+padded[j:j+n]) for j in range(len(padded)-n+1))
    for a,b in zip(words,words[1:]):
        out.add(hashed('p/'+a[-3:]+':'+b[:3]))
    return tuple(out)

def scan(split,data):
    with gzip.open('raw_'+split+'.jsonl.gz','rt') as f:
        count=0
        for i,line in enumerate(f):
            row=json.loads(line)
            assert row['label_file']==data.names[i] and len(row['utterances'])==data.length[i]
            question=()
            result=[]
            for role,text in row['utterances']:
                ids=pieces(text)
                if role==0:
                    question=ids
                # A short, explicit yes or no changes the meaning of the last dispatcher's words.
                normalized=re.sub('[^가-힣]','',text)
                reply=0
                if role==1 and len(normalized)<=12:
                    if normalized.startswith(('아니','아뇨','없','안그래','그렇지않')):reply=3
                    elif normalized.startswith(('예','네','맞','그렇','그런거같')):reply=2
                vals=[h+D*int(role) for h in ids]
                if reply:vals.extend(h+D*reply for h in question)
                result.append(np.asarray(vals or [0],dtype=np.int32))
            yield i,result
            count+=1
        assert count==len(data.names)

def fit_tables(train):
    counts=np.zeros((2,4*D,10),np.int32)
    totals=np.zeros((2,10),np.int64)
    for i,turns in scan('train',train):
        fold=train.fold[i]
        if fold<6:continue
        bank=fold%2
        keys=np.unique(np.concatenate(turns))
        target=np.r_[1,train.y[i]].astype(np.int32)
        counts[bank,keys]+=target
        totals[bank]+=target
    prior=totals[:,1:]/totals[:,0,None]
    # Both disjoint Training halves must support the same sign.
    pos=counts[:,:,1:];n=counts[:,:,:1]
    p=(pos+20*prior[:,None,:])/(n+20)
    lift=logit(p)-logit(prior[:,None,:])
    supported=(n.min(0)>=4)
    lower=np.maximum(lift.min(0),0)*supported
    upper=np.minimum(lift.max(0),0)*supported
    bank=np.hstack([lower,upper]).astype('float32')
    bank[0]=0
    np.save(ROOT/'phrase_table.npy',bank)
    return bank

def make_features(split,data,table):
    values=np.empty((len(data.base),36),np.float32)
    for i,turns in scan(split,data):
        memory=np.zeros(18,np.float32)
        for k,keys in enumerate(turns,data.offsets[i]):
            v=table[keys]
            current=np.r_[v[:,:9].max(0),-v[:,9:].min(0)]
            memory=np.maximum(.97*memory,current)
            values[k]=np.r_[current,memory]
    return torch.tensor(values,device='cuda')

class CueExpert(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj=nn.Sequential(nn.Linear(42,80),nn.LayerNorm(80),nn.GELU())
        self.gru=nn.GRU(80,80,batch_first=True)
        self.out=nn.Sequential(nn.Linear(160,64),nn.GELU(),nn.Dropout(.15),nn.Linear(64,9))
    def forward(self,e,r,t):
        x=self.proj(torch.cat([e,r.float()[...,None],t],-1))
        h,_=self.gru(x)
        return self.out(torch.cat([x,h],-1))

@torch.inference_mode()
def predict(net,data,ids,e,t):
    net.eval()
    q=np.zeros_like(data.base,dtype=np.float32)
    for _,j,m in data.batches(ids,None,128):
        q[j[m].cpu().numpy()]=net(e[j],data.roles[j],t[j])[m].cpu().numpy()
    return q

def fit(train,feat,t):
    ids=np.where((train.fold>0)&(train.fold<6))[0];stop=np.where(train.fold==0)[0]
    rng=np.random.default_rng(2123);torch.manual_seed(2123)
    net=CueExpert().cuda()
    optimizer=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.025)
    prevalence=train.labels[ids].mean(0)
    pos_weight=((1-prevalence)/prevalence).sqrt().clamp(1,4)
    best=-1;at=0
    for epoch in range(1,22):
        net.train()
        for ix,j,m in train.batches(ids,rng,96):
            z=net(feat[j],train.roles[j],t[j]);y=train.labels[ix,None,:].expand_as(z)
            bce=F.binary_cross_entropy_with_logits(z,y,pos_weight=pos_weight,reduction='none').mean(-1)
            row=bce+.6*(1-expected_score((2*z).sigmoid(),y))
            loss=((row*m).sum(1)/m.sum(1)).mean()
            optimizer.zero_grad(set_to_none=True);loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.)
            optimizer.step()
        raw=predict(net,train,stop,feat,t)
        a=metrics(train,raw>=0,stop)['A']
        if a>best:
            best,at=a,epoch;torch.save(net.state_dict(),ROOT/'phrase_net.pt')
        if epoch>=at+4:break
    net.load_state_dict(torch.load(ROOT/'phrase_net.pt',weights_only=True))
    q=predict(net,train,stop,feat,t)
    # Neutral reference is learned on Training calls only, separately for each speaker at turn one.
    first=train.offsets[stop]; roles=train.roles[first].cpu().numpy()
    reference=np.stack([np.median(q[first[roles==r]],0) if (roles==r).sum()>=10 else np.median(q[first],0) for r in (0,1)])
    np.save(ROOT/'phrase_reference.npy',reference)
    print('Training holdout',a,best,at,flush=True)
    return net,reference

def mix(data,anchor,raw,feat,reference,recipe):
    gain,negative=recipe
    first=np.repeat(data.offsets[:-1],data.length)
    r=data.roles[first].cpu().numpy()
    # Gate on the strength of replicated evidence observed so far for this specific symptom.
    support=feat[:,18:27].cpu().numpy()
    reliability=support/(support+1.75)
    residual=np.clip(raw-reference[r],-3,3)
    residual=np.maximum(residual,0)+negative*np.minimum(residual,0)
    return 1/(1+np.exp(-(logit(anchor)+gain*reliability*residual)))

def main():
    assert 'L4' in torch.cuda.get_device_name()
    train,dev=Calls('train.npz'),Calls('dev.npz')
    assert not set(train.groups)&set(dev.groups)
    table=fit_tables(train)
    print('replicated phrase evidence',int((table!=0).any(1).sum()),flush=True)
    tx=make_features('train',train,table);net,ref=fit(train,tx,time_values('train'))
    dx=make_features('dev',dev,table);raw=predict(net,dev,np.arange(len(dev.names)),dx,time_values('dev'))
    anchor=np.load(ANCHOR/'dev_pred.npy')
    recipes=[(.12,0.),(.28,0.),(.50,0.),(.28,.3),(.50,.3),(.28,1.)]
    rows=[]
    for recipe in recipes:
        q=mix(dev,anchor,raw,dx,ref,recipe)
        report=evaluate(dev,q,anchor)
        rows.append(dict(recipe=recipe,report=report))
        print('phrase',recipe,report['candidate']['A'],report['improvement'],report['passed'],flush=True)
    (ROOT/'phrase_dev.json').write_text(json.dumps(rows,indent=2))
    eligible=[(v['report']['candidate']['A'],i) for i,v in enumerate(rows) if v['report']['passed']]
    if not eligible:return
    a,i=max(eligible)
    previous=json.loads((ROOT/'final_selection.json').read_text())
    if previous['passed'] and previous['A']>=a:return
    recipe=rows[i]['recipe']
    (ROOT/'final_selection.json').write_text(json.dumps(dict(passed=True,method='phrase',A=a,recipe=recipe),indent=2))
    (ROOT/'results.json').write_text(json.dumps(rows[i]['report'],indent=2))
    np.save(ROOT/'dev_pred.npy',mix(dev,anchor,raw,dx,ref,recipe))
    val=Calls('validation.npz');assert val.y is None and not set(val.groups)&(set(train.groups)|set(dev.groups))
    vx=make_features('validation',val,table);v=predict(net,val,np.arange(len(val.names)),vx,time_values('validation'))
    np.save(ROOT/'validation_pred.npy',mix(val,np.load(ANCHOR/'validation_pred.npy'),v,vx,ref,recipe))
if __name__=='__main__':main()
