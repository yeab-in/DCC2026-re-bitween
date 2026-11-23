"""Causal Training-only symptom-set experts. Validation labels are not inputs."""
import os
import json
import hashlib
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from fit import Calls, metrics
from set_utility import expected_score

ROOT = Path('set_evidence_1120')
ROOT.mkdir(exist_ok=True)
ANCHOR = Path('hubertframes_models/audio-13')
DEVICE = 'cuda'
SEEDS = (7713, 7921)

def write(name, obj):
    (ROOT/name).write_text(json.dumps(obj, ensure_ascii=False, indent=2))

def time_values(split):
    return torch.as_tensor(np.load('audio_timing_'+split+'.npy'),device=DEVICE,dtype=torch.float32)

def powerset():
    return ((torch.arange(512)[:,None] >> torch.arange(9)) & 1).float()

class Expert(nn.Module):
    def __init__(self, prior, mode):
        super().__init__()
        self.words=nn.Embedding(32768,72,padding_idx=0)
        self.utterance=nn.Sequential(nn.Linear(144,96),nn.LayerNorm(96),nn.GELU())
        self.speaker=nn.Embedding(2,16)
        self.turn=nn.Sequential(nn.Linear(96*3+16+5,112),nn.LayerNorm(112),nn.GELU())
        self.memory=nn.GRU(112,112,batch_first=True)
        self.salience=nn.Linear(112,9)
        self.evidence=nn.Linear(112,9)
        self.encoder=nn.Sequential(nn.Linear(112*2+9,128),nn.LayerNorm(128),nn.GELU(),nn.Dropout(.17))
        self.unary=nn.Linear(128,9)
        self.pairs=nn.Linear(128,36)
        self.card=nn.Linear(128,10)
        self.classifier=nn.Linear(128+9+10,9)
        masks=powerset()
        self.register_buffer('masks',masks)
        left,right=torch.triu_indices(9,9,offset=1)
        self.register_buffer('pair_masks',masks[:,left]*masks[:,right])
        self.register_buffer('sizes',masks.sum(-1).long())
        self.register_buffer('log_prior',torch.tensor(prior,dtype=torch.float))
        self.mode=mode

    def forward(self, tokens, roles, timing):
        present=tokens!=0
        e=self.words(tokens)
        average=e.sum(-2)/present.sum(-1,keepdim=True).clamp_min(1).sqrt()
        maximum=e.masked_fill(~present[...,None],-100).amax(-2)
        maximum=torch.where(present.any(-1,keepdim=True),maximum,0.)
        u=self.utterance(torch.cat([average,maximum],-1))
        index=torch.arange(1,roles.size(1)+1,device=roles.device)[None,:]
        previous=F.pad(torch.where(roles==0,index,0).cummax(1).values[:,:-1],(1,0))
        question=F.pad(u,(0,0,1,0)).gather(1,previous[:,:,None].expand_as(u))
        x=self.turn(torch.cat([u,question,u*question,self.speaker(roles.long()),timing.clamp(-8,8)],-1))
        state,_=self.memory(x)
        a=self.salience(state).clamp(-7,7).exp()
        memory=(self.evidence(state)*a).cumsum(1)/a.cumsum(1)
        h=self.encoder(torch.cat([x,state,memory],-1))
        scores=self.unary(h) @ self.masks.T + self.pairs(h).tanh() @ self.pair_masks.T
        scores=scores+self.card(h)[...,self.sizes]+self.log_prior
        posterior=scores.softmax(-1)
        marginal=posterior @ self.masks
        card=posterior @ F.one_hot(self.sizes,10).float()
        logits=torch.logit(marginal.clamp(1e-5,1-1e-5))+self.classifier(torch.cat([h,marginal,card],-1))
        return logits,scores

def loss_model(net, train, t, ids, j, m):
    logits,joint=net(train.x[j],train.roles[j],t[j])
    y=train.labels[ids,None,:].expand_as(logits)
    idx=(train.labels[ids].long()*(2**torch.arange(9,device=DEVICE))).sum(-1)
    nll=-joint.log_softmax(-1).gather(-1,idx[:,None,None].expand(-1,j.shape[1],1)).squeeze(-1)
    bce=F.binary_cross_entropy_with_logits(logits,y,reduction='none').mean(-1)
    utility=expected_score((logits*2).sigmoid(),y)
    factor=(.65,1.30)[net.mode]
    cost=.26*nll+bce+factor*(1-utility)
    return ((cost*m).sum(1)/m.sum(1)).mean()

@torch.inference_mode()
def infer(net,data,ids,t):
    q=np.zeros((len(data.base),9),np.float32)
    net.eval()
    for _,j,m in data.batches(ids,None,96):
        out=net(data.x[j],data.roles[j],t[j])[0].sigmoid()
        q[j[m].cpu().numpy()]=out[m].cpu().numpy()
    return q

def train_expert(i,train,fit,stop,t):
    rng=np.random.default_rng(SEEDS[i]);torch.manual_seed(SEEDS[i])
    gold=train.y[fit].astype(np.int64)@(2**np.arange(9))
    counts=np.bincount(gold,minlength=512)+.1
    counts[0]=1e-6
    net=Expert(np.log(counts/counts.sum()),i).to(DEVICE)
    opt=torch.optim.AdamW(net.parameters(),lr=.0011,weight_decay=.025)
    best=-1; best_epoch=0
    name=ROOT/f'expert{i}.pt'
    restored = (ROOT/f"expert{i}.fitted").exists() or (i==0 and os.getenv("RESUME_FITTED_0")=="1")
    if restored and not name.is_file(): raise FileNotFoundError(name)
    for epoch in ([] if restored else range(1,13)):
        net.train()
        for ids,j,m in train.batches(fit,rng,64):
            loss=loss_model(net,train,t,ids,j,m)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
        pred=infer(net,train,stop,t)
        a=metrics(train,pred,stop)['A']
        if a>best:
            best, best_epoch=a,epoch
            torch.save(net.state_dict(),name.with_suffix('.tmp'))
            name.with_suffix('.tmp').replace(name)
        print('fit',i,epoch,round(a,6),flush=True)
        if epoch>=best_epoch+3:break
    (ROOT/f"expert{i}.fitted").touch()
    net.load_state_dict(torch.load(name,weights_only=True))
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32=False
    # A caller/dispatcher prefix must produce the same logits when future turns are omitted.
    net.eval()
    with torch.inference_mode():
        _,j,m=next(train.batches(stop[:12],None,12))
        cut=min(3,j.shape[1])
        full=net(train.x[j],train.roles[j],t[j])[0][:,:cut]
        small=net(train.x[j[:,:cut]],train.roles[j[:,:cut]],t[j[:,:cut]])[0]
        torch.testing.assert_close(full,small,atol=2e-5,rtol=2e-5)
    return net

def logit(p):
    p=np.clip(p,1e-5,1-1e-5)
    return np.log(p)-np.log1p(-p)

def blend(anchor, independent, share):
    return 1/(1+np.exp(-((1-share)*logit(anchor)+share*logit(independent))))

def evaluate(data,q,anchor):
    masks=[np.where(data.fold==k)[0] for k in range(3)]
    blocks=[(metrics(data,data.base,ix),metrics(data,anchor,ix),metrics(data,q,ix)) for ix in masks]
    gains=[c['A']-a['A'] for _,a,c in blocks]
    passes=all(g>0 and all(c['FN'][j]<b['FN'][j] for j in (1,6)) for g,(b,a,c) in zip(gains,blocks))
    return dict(passed=passes, partitions=blocks, improvement=gains,
                candidate=metrics(data,q,np.arange(len(data.names))),
                anchor=metrics(data,anchor,np.arange(len(data.names))))

def main():
    assert 'L4' in torch.cuda.get_device_name()
    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.allow_tf32=False
    train,dev=Calls('train.npz'),Calls('dev.npz')
    assert not set(train.groups)&set(dev.groups)
    fit=np.flatnonzero(train.fold>=2);stop=np.flatnonzero(train.fold==0)
    tt,dt=time_values('train'),time_values('dev')
    anchor=np.load(ANCHOR/'dev_pred.npy')
    assert anchor.shape==dev.base.shape
    nets=[train_expert(i,train,fit,stop,tt) for i in range(len(SEEDS))]
    experts=[infer(n,dev,np.arange(len(dev.names)),dt) for n in nets]
    independent=np.mean(experts,axis=0)
    np.save(ROOT/'independent_dev.npy',independent)
    results=[]
    for share in (.08,.18,.32):
        q=blend(anchor,independent,share)
        r=evaluate(dev,q,anchor)
        results.append((r,share))
        print('dev',share,r['improvement'],r['passed'],flush=True)
    write('dev_candidates.json',results)
    eligible=[(r['candidate']['A'],share,r) for r,share in results if r['passed']]
    if not eligible:
        write('decision.json',dict(passed=False))
        return
    _,share,r=max(eligible,key=lambda row:row[0])
    write('decision.json',dict(passed=True,share=share,training_only=True,threshold=.5))
    write('results.json',r)
    np.save(ROOT/'dev_pred.npy',blend(anchor,independent,share))
    val=Calls('validation.npz')
    assert val.y is None and not set(val.groups)&(set(train.groups)|set(dev.groups))
    vt=time_values('validation')
    independent=np.mean([infer(n,val,np.arange(len(val.names)),vt) for n in nets],axis=0)
    np.save(ROOT/'validation_pred.npy',blend(np.load(ANCHOR/'validation_pred.npy'),independent,share))
if __name__=='__main__':main()
