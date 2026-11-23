"""Training-only multi-label and symptom-set reader of leading complaint and recent evidence."""
from pathlib import Path
import gzip, json, re, sys
from functools import lru_cache
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel,AutoTokenizer
from context_vocab import PAT
from turn_model import loadmeta,digest

REV='87285578b4686b6d190abd40e947a2a416add6de'
MODEL='beomi/KcELECTRA-base-v2022'
seed=2822
@lru_cache(160000)
def describe(s):
    s=s.strip()
    med=any(p.search(s) for p in PAT[:31]) or bool(re.search('아파|아프|통증|어지|토를|구토|구역|울렁|메스|못하|아픈',s))
    admin=bool(re.search('주소|도로명|번지|개인정보|아파트|전화번호|현관|도착|출동|호수|우편번호|몇층|몇 층',s))
    filler=len(re.sub('[^가-힣]','',s))<=3 or bool(re.fullmatch('(?:네|예|아|감사합니다|알겠습니다|여보세요|잠시만요|수고하세요|맞습니다|안녕하세요)[ .,!?]*',s))
    return med,admin,filler
def summaries(turns):
    first=[];evidence=[];lastmedical=None;prior_question=None;initial=''
    for r,s in turns:
        med,admin,filler=describe(s)
        if r==0:
            prior_question=s.strip()[:100] if med else None
        else:
            t='환자 '+s.strip()[:190]
            if prior_question and (med or not admin):
                t='119 '+prior_question+' / '+t
            if not initial: initial=t
            if len(first)<2 and (med or (not filler and not admin)) and t not in first:first.append(t)
            if med or (prior_question and not admin):
                if t not in evidence[-2:]:evidence.append(t)
            if not admin and not filler:lastmedical=t
            prior_question=None
        parts=list(dict.fromkeys((first[:1]+evidence[-2:]+first[1:]+([lastmedical] if lastmedical else []))))
        yield ' / '.join(parts[:4]) if parts else (initial or '119 신고 접수')
def tokenize_split(s,tok,m):
    texts={};index=[]
    with gzip.open('prefix_'+s+'.jsonl.gz','rt') as f:
        for i,line in enumerate(f):
            row=json.loads(line)
            assert row['label_file']==m['names'][i] and len(row['utterances'])==np.diff(m['offsets'][i:i+2])[0]
            texts_i=list(summaries(row['utterances']))
            if i%500==0:
                t=min(7,len(texts_i));assert list(summaries(row['utterances'][:t]))==texts_i[:t]
            for text in texts_i:index.append(texts.setdefault(text,len(texts)))
    values=list(texts);ids=np.zeros((len(values),96),np.int32)
    for i in range(0,len(values),2048):
        a=tok(values[i:i+2048],max_length=96,truncation=True,padding=True,return_tensors='np')['input_ids']
        ids[i:i+len(a),:a.shape[1]]=a
    print('summaries',s,len(index),len(values),flush=True)
    return torch.from_numpy(ids).cuda(),np.array(index),np.count_nonzero(ids,1)
class LowRank(nn.Module):
    def __init__(self,base):
        super().__init__();self.linear=base;self.a=nn.Linear(base.in_features,8,bias=False);self.b=nn.Linear(8,base.out_features,bias=False);nn.init.zeros_(self.b.weight)
    def forward(self,x):return self.linear(x)+self.b(self.a(x))*2.
class Chief(nn.Module):
    def __init__(self,sets):
        super().__init__();self.enc=AutoModel.from_pretrained(MODEL,revision=REV);self.enc.requires_grad_(False)
        for layer in self.enc.encoder.layer[-4:]:
            att=layer.attention.self
            att.query=LowRank(att.query);att.value=LowRank(att.value)
        self.proj=nn.Sequential(nn.Linear(1536,256),nn.LayerNorm(256),nn.GELU(),nn.Dropout(.12));self.head=nn.Linear(256,9);self.joint=nn.Linear(256,len(sets))
        self.register_buffer('sets',torch.tensor(sets).float())
    def forward(self,x):
        mask=x!=0
        with torch.autocast('cuda',dtype=torch.bfloat16):
            h=self.enc(x.long(),attention_mask=mask).last_hidden_state
            v=self.proj(torch.cat((h[:,0],(h*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True)),1))
            a=self.head(v);b=self.joint(v)
        return a.float(),b.float()
def batch(ids,lens,order):
    k=ids[order];length=int(lens[order].max());return k[:,:length]
def train(t,tok):
    bank,inv,lens=tokenize_split('train',tok,t)
    with np.load('teacher_sample.npz') as f:positions=f['index'];teacher=torch.tensor(f['logits'],device='cuda').sigmoid()
    call=np.searchsorted(t['offsets'][1:],positions,side='right');ids=inv[positions]
    train_mask=t['partition'][call]>=2;stop=np.flatnonzero(t['partition'][call]==1)[::3]
    vocab=np.unique(t['y'][np.unique(call[train_mask])],axis=0)
    look={tuple(row):j for j,row in enumerate(vocab)}
    cats=torch.tensor([look.get(tuple(t['y'][i]),-100) for i in call],device='cuda')
    target=torch.tensor(t['y'][call],device='cuda').float()
    rng=np.random.default_rng(seed);torch.manual_seed(seed);net=Chief(vocab).cuda()
    enabled={k:v for k,v in net.named_parameters() if v.requires_grad}
    opt=torch.optim.AdamW([{'params':[v for k,v in enabled.items() if k.startswith('enc.')],'lr':.00045},{'params':[v for k,v in enabled.items() if not k.startswith('enc.')],'lr':.0006}],weight_decay=.02)
    def loss(j):
        a,b=net(batch(bank,lens,ids[j]));z=target[j];p=(b.softmax(1)@net.sets).clamp(1e-5,1-1e-5)
        ce=F.cross_entropy(b,cats[j],ignore_index=-100,reduction='none')
        return .8*F.binary_cross_entropy_with_logits(a,z)+.45*F.binary_cross_entropy(p,z)+.35*ce.mean()+.20*F.binary_cross_entropy_with_logits(a,teacher[j])
    ix=np.flatnonzero(train_mask); best=np.inf
    for ep in range(1,5):
        # One prefix for every training call each epoch, balanced over short and long observed histories.
        perm=rng.permutation(ix);_,pick=np.unique(call[perm],return_index=True);selected=perm[pick];rng.shuffle(selected)
        net.train();net.enc.embeddings.eval()
        for layer in net.enc.encoder.layer[:-4]:layer.eval()
        for k in range(0,len(selected),64):
            j=selected[k:k+64];opt.zero_grad(set_to_none=True);l=loss(j);l.backward()
            nn.utils.clip_grad_norm_(enabled.values(),1.);opt.step()
            if k%6400==0:print('FIT epoch',ep,'calls',k,'of',len(selected),'loss',round(float(l.detach()),4),flush=True)
        net.eval()
        with torch.inference_mode():v=sum(float(loss(j))*len(j) for j in np.array_split(stop,max(1,len(stop)//96)))/len(stop)
        print('chief epoch',ep,'Training holdout loss',v,flush=True)
        if v<best-.001:
            best=v;torch.save(dict(params={k:x.detach().cpu() for k,x in enabled.items()},vocab=vocab.tolist(),revision=REV,epoch=ep,loss=v),'chief.pt')
        else:break
    return restore()
def restore():
    st=torch.load('chief.pt',map_location='cpu',weights_only=True);assert st['revision']==REV
    n=Chief(st['vocab']);missing,extra=n.load_state_dict(st['params'],strict=False)
    assert not extra and set(st['params'])=={k for k,v in n.named_parameters() if v.requires_grad}
    return n.cuda().eval()
@torch.inference_mode()
def infer(s,m,tok,net):
    bank,inv,lens=tokenize_split(s,tok,m);order=np.argsort(lens);q=np.zeros((len(bank),9),np.float32)
    for j in np.array_split(order,max(1,len(order)//120)):
        a,b=net(batch(bank,lens,j));q[j]=(.55*a.sigmoid()+.45*(b.softmax(1)@net.sets)).cpu().numpy()
    np.save('chief_'+s+'_votes.npy',q[inv]);print('chief predictions',s,len(inv),flush=True)
if __name__=='__main__':
    assert 'L4' in torch.cuda.get_device_name()
    s=sys.argv[1];tok=AutoTokenizer.from_pretrained(MODEL,revision=REV);t=loadmeta('train');d=loadmeta('dev');assert not set(t['groups'])&set(d['groups'])
    if s=='dev':
        assert all(digest(k)==v for k,v in json.loads(Path('chief_inputs.json').read_text()).items())
        n=train(t,tok);infer(s,d,tok,n)
    else:
        assert json.loads(Path('chief_mix_decision.json').read_text())['selection']['passed'];v=loadmeta(s);assert 'y' not in v
        assert not set(v['groups'])&(set(d['groups'])|set(t['groups']));infer(s,v,tok,restore())
