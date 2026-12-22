"""증상 모델과 중단 모델의 계산 함수입니다."""
import numpy as np
import torch
from torch import nn

def probability_logit(p):
    p=np.clip(p,1e-6,1-1e-6)
    return np.log(p)-np.log1p(-p)

def sigmoid(x):
    return 1/(1+np.exp(-x))

def prefix_ids(encoded,k,bos,sep,max_len):
    body=[]
    for tokens in encoded[:k]:
        body.extend(tokens)
        body.append(sep)
    return [bos]+body[-(max_len-1):]

def features46(p,stack,steps,starts):
    previous=np.roll(p,1,axis=0)
    previous[starts]=p[starts]
    pred=p>=.5
    same=np.r_[False,(pred[1:]==pred[:-1]).all(1)]
    same[starts]=False
    run=np.ones(len(p),dtype=np.float32)
    for row in range(1,len(p)):run[row]=run[row-1]+1 if same[row] else 1
    def entropy(v):
        v=np.clip(v,1e-6,1-1e-6)
        return -(v*np.log(v)+(1-v)*np.log(1-v))
    h=entropy(p)
    hm=np.mean([entropy(m).mean(1) for m in stack],axis=0)
    top=p.argmax(1)
    base=np.hstack([p,p-previous,np.log1p(steps)[:,None],pred.sum(1)[:,None],
        p.max(1)[:,None],np.where(pred,p,1.).min(1)[:,None],run[:,None],
        stack.std(0).mean(1)[:,None],h.mean(1)[:,None],hm[:,None],
        (h.mean(1)-hm)[:,None],h[np.arange(len(p)),top][:,None]]).astype(np.float32)
    lag=[]
    for k in [2,3]:
        old=np.r_[p[:k],p[:-k]]
        lag.append(np.where(steps[:,None]>k,p-old,0.))
    return np.hstack([base,*lag]).astype(np.float32)

def stop_network():
    return nn.Sequential(nn.Linear(46,64),nn.ReLU(),nn.Dropout(0),nn.Linear(64,64),nn.ReLU(),nn.Dropout(0),nn.Linear(64,1))

class PrefixClassifier(nn.Module):
    def __init__(self,encoder,hidden,dropout):
        super().__init__()
        self.encoder=encoder
        self.dropout=nn.Dropout(dropout)
        self.label_q=nn.Parameter(torch.zeros(9,hidden))
        self.label_w=nn.Parameter(torch.zeros(9,hidden))
        self.label_b=nn.Parameter(torch.zeros(9))
        self.scale=hidden**-.5

    def forward(self,input_ids,attention_mask):
        h=self.encoder(input_ids=input_ids,attention_mask=attention_mask).last_hidden_state
        scores=torch.einsum('bld,cd->bcl',h,self.label_q.to(h.dtype))*self.scale
        scores=scores.masked_fill(attention_mask[:,None,:]==0,torch.finfo(scores.dtype).min)
        pooled=torch.einsum('bcl,bld->bcd',scores.softmax(-1),h)
        return (self.dropout(pooled)*self.label_w.to(h.dtype)).sum(-1)+self.label_b
