"""Past-only dialogue encoder, estimating a joint posterior and an independent turn update."""
import gzip
import hashlib
import json
import re
import sys
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

BINS=100003
WIDTH=64
def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def loadmeta(split):
    with np.load(split+'_meta.npz') as f:return {k:f[k] for k in f}
def norm(text):
    return re.sub(r'\s+',' ',re.sub(r'[^가-힣a-z0-9 ]',' ',text.lower())).strip()
@lru_cache(300000)
def hashkey(s):
    return 1+int.from_bytes(hashlib.blake2s(s.encode(),digest_size=4).digest(),'little')%(BINS-1)
@lru_cache(150000)
def vector(text):
    t=norm(text);w=t.split()
    features=['w:'+x for x in w]+['p:'+x+'_'+y for x,y in zip(w,w[1:])]
    joined=t.replace(' ','')
    for n in (2,3):
        features+=['c:'+joined[i:i+n] for i in range(len(joined)-n+1)]
    if len(features)>WIDTH:features=features[:WIDTH//2]+features[-WIDTH//2:]
    return [hashkey(s) for s in features] or [hashkey('<empty>')]
def acts(t):
    t=norm(t);s=t.replace(' ','')
    return (len(s),len(t.split()),bool(re.fullmatch(r'(네|예|아|어|응|음|여보세요|감사합니다|알겠습니다|잠시만요|개인정보|[0-9])+',s)),
      bool(re.search('주소|몇층|번지|위치|출동|도착|공동현관|전화번호|개인정보|문을열',s)),
      bool(re.search('인가요|세요|한가요|나요|있어요|습니까|어떠|어디|언제부터',s)),
      bool(re.search('아니|없|안해|안했|못해|못했',s)))
def token_data(split,m):
    sw=[];sx=np.zeros((m['offsets'][-1],WIDTH),np.int32)
    ctx=np.empty((len(sx),8),np.float32);r=np.empty(len(sx),np.int64)
    with gzip.open(split+'.jsonl.gz','rt') as f:
        i=-1
        for i,line in enumerate(f):
            row=json.loads(line);o=m['offsets'][i]; turns=row['utterances']
            assert row['label_file']==m['names'][i] and len(turns)==m['offsets'][i+1]-o
            for j,(speaker,t) in enumerate(turns):
                v=vector(t);sx[o+j,:len(v)]=v;r[o+j]=speaker
                length,words,short,addr,question,denial=acts(t)
                ctx[o+j]=[np.log1p(length)/4,np.log1p(words)/3,short,addr,question,denial,speaker,np.log1p(j)/3]
        assert i+1==len(m['names'])
    return torch.from_numpy(sx).cuda(),torch.from_numpy(ctx).cuda(),r
def batches(m,ids,shuffle=False,rng=None):
    ids=np.array(ids,copy=True);length=np.diff(m['offsets'])
    if shuffle:rng.shuffle(ids)
    for p in range(0,len(ids),112):
        ix=ids[p:p+112];tt=np.arange(length[ix].max())
        valid=tt[None]<length[ix,None];rows=np.where(valid,m['offsets'][ix,None]+tt,0)
        yield ix,torch.as_tensor(rows,device='cuda'),torch.as_tensor(valid,device='cuda')
class TurnNet(nn.Module):
    def __init__(self,sets):
        super().__init__()
        self.register_buffer('sets',torch.tensor(sets,dtype=torch.float32))
        self.emb=nn.Embedding(BINS,72,padding_idx=0)
        self.enc=nn.Sequential(nn.Linear(72+8,96),nn.LayerNorm(96),nn.GELU())
        self.gru=nn.GRU(96*2,112,batch_first=True)
        self.mix=nn.Sequential(nn.Linear(112+96*2,128),nn.LayerNorm(128),nn.GELU(),nn.Dropout(.18))
        self.output=nn.Linear(128,len(sets));self.direct=nn.Linear(128,9)
    def forward(self,x,c):
        v=self.emb(x).sum(-2)/(x!=0).sum(-1,keepdim=True).clamp_min(1).sqrt()
        u=self.enc(torch.cat((v,c),-1));prev=F.pad(u[:,:-1],(0,0,1,0));z=torch.cat((u,prev),-1)
        mem,_=self.gru(z);h=self.mix(torch.cat((mem,z),-1))
        return self.output(h),self.direct(h)
def prob(net,x,c):
    post,z=net(x,c)
    return post.softmax(-1),z.sigmoid()
def train(m,features):
    x,c,_=features;y=m['y'];ids=np.flatnonzero(m['partition']>=2);stop=np.flatnonzero(m['partition']<2)
    vals,inv=np.unique(y,axis=0,return_inverse=True)
    # Training-only set inventory, with singleton vocabulary supported even in a fold with few positives.
    vocab=np.unique(np.concatenate([y[ids],np.eye(9,dtype=np.uint8)]),axis=0)
    labels=torch.as_tensor(y,device='cuda',dtype=torch.float32)
    lookup={bytes(a):j for j,a in enumerate(vocab)}
    index=torch.tensor([lookup.get(bytes(t),-100) for t in y],device='cuda')
    torch.manual_seed(814);rng=np.random.default_rng(814);net=TurnNet(vocab).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0016,weight_decay=.018)
    best=np.inf;epoch_best=0
    def calc(ix,rows,mask):
        s,z=net(x[rows],c[rows]); yy=labels[ix,None].expand_as(z)
        ce=F.cross_entropy(s.flatten(0,1),index[ix,None].expand_as(mask).flatten(),reduction='none').view_as(mask)
        bce=F.binary_cross_entropy_with_logits(z,yy,reduction='none').mean(-1)
        p=(s.softmax(-1)@net.sets).clamp(1e-5,1-1e-5)
        bcem=F.binary_cross_entropy(p,yy,reduction='none').mean(-1)
        t=torch.arange(mask.size(1),device='cuda')
        weights=(1.+1.5*(t<7))*mask
        return ((weights*(.35*ce+bce+bcem)).sum(1)/weights.sum(1)).mean()
    for epoch in range(1,14):
        net.train()
        for ix,rows,mask in batches(m,ids,True,rng):
            opt.zero_grad(set_to_none=True);l=calc(ix,rows,mask);l.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.5);opt.step()
        net.eval()
        with torch.no_grad():
            loss=sum(float(calc(ix,rows,mask))*len(ix) for ix,rows,mask in batches(m,stop))/len(stop)
        print('epoch',epoch,'Training holdout loss',loss,flush=True)
        if loss<best-.0005:
            best=loss;epoch_best=epoch;torch.save(dict(weights=net.state_dict(),sets=vocab.tolist(),best_epoch=epoch), 'turn_expert.pt')
        if epoch>=epoch_best+3:break
    return restore()
def restore():
    p=torch.load('turn_expert.pt',map_location='cpu',weights_only=True)
    net=TurnNet(p['sets']).cuda();net.load_state_dict(p['weights']);return net.eval()
def tables(sets):
    # For every current prediction, the Jaccard gain of including a label vs excluding it.
    keys=np.arange(512)[:,None]&(1<<np.arange(9))
    y=sets.astype(bool)
    result=np.empty((512,len(y),9),np.float32)
    def j(x):
        union=(x[:,None]|y[None]).sum(-1);return np.where(union,(x[:,None]&y[None]).sum(-1)/union.clip(1),1.)
    for k in range(9):
        p=keys>0;p[:,k]=True;with_k=j(p);p[:,k]=False;result[:,:,k]=with_k-j(p)
    return torch.tensor(result,device='cuda')
@torch.inference_mode()
def signals(net,m,feat,anchor):
    x,ctx,_=feat;n=len(x);signed=np.zeros((n,9),np.float32);raw=np.zeros_like(signed)
    table=tables(net.sets.cpu().numpy());powers=2**np.arange(9)
    mask_code=torch.tensor((anchor>=.5).astype('int32')@powers,device='cuda')
    for ix,j,mask in batches(m,np.arange(len(m['names']))):
        post,p=prob(net,x[j],ctx[j]);rows=j[mask]
        # Identical result for each prefix run on its own, independent of padding/future.
        if ix[0]==0:
            for step in (1,3,6):
                aa,bb=prob(net,x[j[:3,:step]],ctx[j[:3,:step]])
                torch.testing.assert_close(aa[:,-1],post[:3,step-1],rtol=2e-4,atol=1e-5)
        pp=post[mask];utility=torch.bmm(pp[:,None],table[mask_code[rows]]).squeeze(1)
        signed[rows.cpu().numpy()]=utility.cpu().numpy()
        raw[rows.cpu().numpy()]=(.5*(pp@net.sets+p[mask])).cpu().numpy()
    return signed,raw
def sigmoid(z):return 1/(1+np.exp(-np.clip(z,-40,40)))
def logit(p):
    a=np.clip(p,.00001,.99999);return np.log(a)-np.log1p(-a)
def combine(m,anchor,feat,signal,config):
    utility,opinion=signal;_,ctx,role=feat;ctx=ctx.cpu().numpy()
    z=logit(anchor);last=np.arange(len(z))-1;last[m['offsets'][:-1]]=m['offsets'][:-1]
    t=np.arange(len(z))-np.repeat(m['offsets'][:-1],np.diff(m['offsets']))
    # Role and recognized conversational markers are observable at the time of the decision.
    neutral=np.maximum(ctx[:,2],ctx[:,3]);dispatcher=(role==0).astype(np.float32)
    weight=.22+.78*np.maximum(neutral,.60*dispatcher)
    keep,op,early=config
    carry=(z[last]-z).clip(-2.5,2.5)
    # History is allowed to override a change only when the independent posterior favors it.
    same=(carry*utility)>0
    evidence=np.clip(utility*5.,-2.,2.)
    delta=keep*weight[:,None]*carry*same
    region=np.where(t<8,1.,.23) if early else (.3+.7*weight)
    if op:delta+=op*region[:,None]*evidence
    return sigmoid(z+delta)
def score(m,p):
    b=p>=.5;y=np.repeat(m['y'].astype(bool),np.diff(m['offsets']),0)
    u=(y|b).sum(1);r=np.where(u,(y&b).sum(1)/u.clip(1),1.)
    a=np.add.reduceat(r,m['offsets'][:-1])/np.diff(m['offsets'])
    fn=np.add.reduceat((y&~b).astype(np.int32),m['offsets'][:-1],axis=0)
    return a,fn
CONFIGS=[(.35,0.,True),(.70,0.,True),(0.,.18,True),(0.,.4,True),(.45,.18,True),(.45,.35,False)]
def report(m,anchor,p):
    a,f=score(m,p);old,oldfn=score(m,anchor);_,rf=score(m,m['reference_decisions'])
    fold=m['partition'];base=[(fold==i) for i in range(3)]
    half=np.array([int(hashlib.sha256(('turn-confirm:'+str(g)).encode()).hexdigest()[:8],16)%2 for g in m['groups']])
    d=a-old
    return dict(A=float(a.mean()),previous=float(old.mean()),fold=[float(d[k].mean()) for k in base],
       select=float(d[half==0].mean()),confirm=float(d[half==1].mean()),
       fn_change_pr16=[(f[k]-rf[k]).sum(0)[[1,6]].tolist() for k in base],
       fn_change_anchor=[(f[k]-oldfn[k]).sum(0)[[1,6]].tolist() for k in base])
def pass_gate(r):
    return min(r['fold'])>0 and min(r['select'],r['confirm'])>0 and np.max(r['fn_change_pr16'])<0
def main():
    assert 'L4' in torch.cuda.get_device_name();torch.set_float32_matmul_precision('highest');torch.backends.cudnn.allow_tf32=False
    expected=json.loads(Path('inputs.json').read_text());assert all(digest(k)==v for k,v in expected.items())
    m=loadmeta('train');d=loadmeta('dev')
    assert not set(m['groups'])&set(d['groups'])
    if sys.argv[-1]=='fit':
        tf=token_data('train',m);net=train(m,tf);del tf;torch.cuda.empty_cache()
    else:net=restore()
    df=token_data('dev',d);p=np.load('dev_anchor.npy');s=signals(net,d,df,p)
    results=[report(d,p,combine(d,p,df,s,c)) for c in CONFIGS]
    # Choose on the discovery half. Report the confirmation half once for that candidate.
    eligible=[i for i,r in enumerate(results) if r['select']>0]
    index=max(eligible,key=lambda i:results[i]['select']) if eligible else None
    ok=index is not None and pass_gate(results[index])
    frozen=dict(config=CONFIGS[index] if index is not None else None,passed=bool(ok),threshold=.5,
         dev=results[index] if index is not None else None,weights_sha=digest('turn_expert.pt'),source_sha=digest(__file__))
    Path('turn_report.json').write_text(json.dumps(dict(frozen=frozen,candidates=results),indent=2))
    print('decision',json.dumps(frozen),flush=True)
    if ok:
        cfg=frozen['config'];np.save('turn_dev.npy',combine(d,p,df,s,cfg))
        v=loadmeta('validation');assert 'y' not in v and not set(v['groups'])&(set(m['groups'])|set(d['groups']))
        vf=token_data('validation',v);vp=np.load('validation_anchor.npy')
        np.save('turn_validation.npy',combine(v,vp,vf,signals(net,v,vf,vp),cfg))
if __name__=='__main__':main()
