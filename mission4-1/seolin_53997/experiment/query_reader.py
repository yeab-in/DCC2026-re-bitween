"""Read each observed conversation with the same learned question head for all nine symptoms."""
from pathlib import Path
import gzip,json,sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoTokenizer,AutoModel
from chief import summaries,describe
from turn_model import loadmeta,digest
MODEL='Qwen/Qwen2.5-1.5B-Instruct'
REV='989aa7980e4cf806f80c7fef2b1adb7bc71aa306'
class RankAdapter(nn.Module):
    def __init__(self,linear):
        super().__init__();self.base=linear;self.a=nn.Linear(linear.in_features,12,bias=False,dtype=torch.bfloat16);self.b=nn.Linear(12,linear.out_features,bias=False,dtype=torch.bfloat16);nn.init.zeros_(self.b.weight)
    def forward(self,x):return self.base(x)+self.b(self.a(x))*2
def inputs(turns):
    last=''
    for (role,s),summary in zip(turns,summaries(turns)):
        if role==0 and describe(s)[0]:last=' / 방금 119 질문 '+s[:100]
        elif role==1:last=''
        yield summary+last
class Rows:
    def __init__(self,split,m,tok,positions=None):
        self.idx=np.zeros(m['offsets'][-1],np.int32)
        select=np.zeros(len(self.idx),bool) if positions is not None else np.ones(len(self.idx),bool)
        if positions is not None:select[positions]=True
        texts={}
        with gzip.open('prefix_'+split+'.jsonl.gz','rt') as f:
            for i,line in enumerate(f):
                r=json.loads(line);assert r['label_file']==m['names'][i] and len(r['utterances'])==m['offsets'][i+1]-m['offsets'][i]
                for j,t in enumerate(inputs(r['utterances']),m['offsets'][i]):
                    if select[j]:self.idx[j]=texts.setdefault(t,len(texts))
                if i%700==0:
                    n=min(5,len(r['utterances']));assert list(inputs(r['utterances'][:n]))==list(inputs(r['utterances']))[:n]
        pre=tok.encode('119 대화에서 신고된 증상을 구분하세요.\n',add_special_tokens=False)
        suffix=[];indices=[]
        for sym in m['classes']:
            suffix+=tok.encode('\n'+str(sym)+'?',add_special_tokens=False);indices.append(len(suffix)-1)
        strings=list(texts);self.blocks=[];self.lens=[]
        self.indices=np.array(indices)-len(suffix)
        for a in range(0,len(strings),2048):
            ids=tok(strings[a:a+2048],add_special_tokens=False,verbose=False)['input_ids']
            for row in ids:
                if len(row)>85:row=row[:43]+row[-42:]
                words=pre+row+suffix;self.blocks.append(np.array(words,np.int32));self.lens.append(len(words))
        self.lens=np.array(self.lens);print('query summaries',split,len(texts),'length max',self.lens.max(),flush=True)
    def batch(self,j):
        length=self.lens[j];mat=np.zeros((len(j),int(max(length))),np.int32)
        for i,k in enumerate(j):mat[i,:length[i]]=self.blocks[k]
        return torch.as_tensor(mat,device='cuda'),torch.as_tensor(length,device='cuda'),torch.as_tensor(self.indices,device='cuda')
class Reader(nn.Module):
    def __init__(self):
        super().__init__();self.lm=AutoModel.from_pretrained(MODEL,revision=REV,dtype=torch.bfloat16,attn_implementation='sdpa')
        self.lm.requires_grad_(False);dim=self.lm.config.hidden_size
        for layer in self.lm.layers[-7:]:
            for name in ('q_proj','v_proj'):
                orig=getattr(layer.self_attn,name);setattr(layer.self_attn,name,RankAdapter(orig))
        self.read=nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,160),nn.GELU(),nn.Dropout(.12),nn.Linear(160,1))
    def forward(self,bat):
        x,n,ix=bat;mask=torch.arange(x.size(1),device='cuda')[None]<n[:,None]
        h=self.lm(x.long(),attention_mask=mask,use_cache=False).last_hidden_state
        selected=h[torch.arange(x.size(0),device='cuda')[:,None],n[:,None]+ix[None]].float()
        return self.read(selected).squeeze(-1)
def fit(m,tok):
    with np.load('teacher_sample.npz') as f:pos=f['index'];ro=torch.as_tensor(f['logits'],device='cuda').sigmoid()
    group=np.searchsorted(m['offsets'][1:],pos,side='right');part=m['partition'][group]
    bank=Rows('train',m,tok,pos);target=torch.tensor(m['y'][group],device='cuda').float();rng=np.random.default_rng(9415);torch.manual_seed(9415)
    net=Reader().cuda();params={k:v for k,v in net.named_parameters() if v.requires_grad}
    opt=torch.optim.AdamW([{'params':[v for k,v in params.items() if k.startswith('lm.')],'lr':.00024},
      {'params':[v for k,v in params.items() if k.startswith('read.')],'lr':.00035}],weight_decay=.015)
    fi=np.flatnonzero(part>=2);stop=np.flatnonzero(part==1)[::6];best=np.inf
    def obj(j):
        z=net(bank.batch(bank.idx[pos[j]]));p=z.sigmoid();y=target[j]
        # Smooth overlap and binary likelihood are both computed against Training labels only.
        inter=(p*y).sum(1);uni=(p+y-p*y).sum(1)
        return F.binary_cross_entropy_with_logits(z,y)+.38*(1-(inter/uni.clamp_min(1e-6)).mean())+.16*F.binary_cross_entropy_with_logits(z,ro[j])
    for ep in range(1,4):
        perm=rng.permutation(fi);_,ix=np.unique(group[perm],return_index=True);j=perm[ix];rng.shuffle(j);net.train()
        # Batch similar lengths within each random block; no length features are passed to the model.
        for chunk,start in enumerate(range(0,len(j),512)):
            pool=j[start:start+512];pool=pool[np.argsort(bank.lens[bank.idx[pos[pool]]])]
            for ids in np.array_split(pool,max(1,(len(pool)+31)//32)):
                opt.zero_grad(set_to_none=True);loss=obj(ids);loss.backward();nn.utils.clip_grad_norm_(params.values(),1.);opt.step()
            if chunk%10==0:print('query FIT',ep,start,len(j),'loss',round(float(loss.detach()),4),flush=True)
        net.eval()
        with torch.inference_mode():v=sum(float(obj(ids))*len(ids) for ids in np.array_split(stop,(len(stop)+47)//48))/len(stop)
        print('query Train-only held loss',ep,v,flush=True)
        if v>=best-.001:break
        best=v;torch.save(dict(revision=REV,params={k:x.detach().cpu() for k,x in params.items()},epoch=ep,loss=v),'query.pt')
    net.load_state_dict(torch.load('query.pt',map_location='cpu',weights_only=True)['params'],strict=False);return net.eval()
@torch.inference_mode()
def infer(s,m,tok,net):
    b=Rows(s,m,tok);order=np.argsort(b.lens);v=np.zeros((len(order),9),np.float32)
    for j in np.array_split(order,max(1,(len(order)+47)//48)):
        v[j]=net(b.batch(j)).sigmoid().cpu().numpy()
    assert np.isfinite(v).all();np.save('query_'+s+'_votes.npy',v[b.idx])
    print('query predictions',s,len(b.idx),flush=True)
def main():
    assert 'L4' in torch.cuda.get_device_name();s=sys.argv[1];m=loadmeta(s);tok=AutoTokenizer.from_pretrained(MODEL,revision=REV);t=loadmeta('train')
    assert not set(t['groups'])&set(m['groups'])
    if s=='dev':net=fit(t,tok)
    else:
        j=json.loads(Path('query_mix_decision.json').read_text());assert 'y' not in m and j['selection']['passed'] and digest('query.pt')==j['weights']
        net=Reader().cuda();st=torch.load('query.pt',weights_only=True);assert st['revision']==REV
        net.load_state_dict(st['params'],strict=False);net.eval()
    infer(s,m,tok,net)
if __name__=='__main__':main()
