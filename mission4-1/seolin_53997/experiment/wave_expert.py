"""Learn what a caller's voice adds beyond the matched text-only RoBERTa probabilities."""
import json,sys
from pathlib import Path
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
from transformers import WavLMModel
from turn_model import loadmeta,sigmoid,logit,report,score,pass_gate,digest
from ensemble import gh
REV='4c66d4806a428f2e922ccfa1a962776e232d487b'
MODEL='microsoft/wavlm-base-plus'
D=192
@torch.inference_mode()
def encode(s):
    manifest=json.loads(Path('wave_'+s+'_manifest.json').read_text())
    cache=Path('wavlm_'+s+'_emb.npz')
    if cache.exists():
        v=np.load(cache);assert str(v['manifest'])==digest('wave_'+s+'_manifest.json');return v['ids'],v['a']
    enc=WavLMModel.from_pretrained(MODEL,revision=REV).eval().cuda()
    g=torch.Generator().manual_seed(16319)
    proj=[(torch.randn(768,32,generator=g)/np.sqrt(768)).cuda() for _ in range(3)]
    ids=[];out=[]
    with torch.autocast('cuda',dtype=torch.float16):
        for n,(name,key) in enumerate(manifest['parts'].items()):
            assert digest(name)==key
            with np.load(name) as d:row=d['index'];sample=d['wave']
            ids.append(row)
            for start in range(0,len(row),112):
                wave=torch.as_tensor(sample[start:start+112],device='cuda').float()/127
                wave=wave.sign()*torch.expm1(wave.abs()*np.log(256))/255
                wave=F.interpolate(wave[:,None],scale_factor=2,mode='linear',align_corners=False)[:,0]
                wave=(wave-wave.mean(1,keepdim=True))/wave.std(1,keepdim=True).clamp_min(.0001)
                hs=enc(wave,output_hidden_states=True).hidden_states
                vectors=[]
                for j,layer in enumerate((3,7,12)):
                    x=hs[layer].float()@proj[j];vectors.extend([x.mean(1),x.std(1,unbiased=False)])
                v=torch.cat(vectors,1).float();assert torch.isfinite(v).all();out.append(v.cpu().numpy().astype('float16'))
            if n%8==0:print('WavLM',s,n+1,'of',len(manifest['parts']),flush=True)
    idx=np.concatenate(ids);a=np.concatenate(out);assert len(idx)==manifest['n'] and (np.diff(idx)>0).all() and a.shape==(len(idx),D)
    np.savez(cache,ids=idx,a=a,manifest=digest('wave_'+s+'_manifest.json'));return idx,a
def prepare(s,m,rows,z):
    sel,a=encode(s);group=np.searchsorted(m['offsets'][1:],rows,side='right');start=m['offsets'][group];last=np.searchsorted(sel,rows,side='right')-1
    valid=(last>=0)&(sel[last.clip(0)]>=start);first=np.searchsorted(sel,start)
    f=np.zeros((len(rows),D*2),np.float32)
    if valid.any():
        l=last[valid];b=first[valid];sum_a=np.r_[np.zeros((1,D)),np.cumsum(a,axis=0,dtype=np.float64)]
        f[valid]=np.column_stack((a[l],(sum_a[l+1]-sum_a[b])/(l+1-b)[:,None]))
    age=np.where(valid,rows-sel[last.clip(0)],0);seen=np.where(valid,last-first+1,0)
    role=np.load('context_'+s+'.npz')['role'][rows]
    ctx=np.column_stack((z/3,sigmoid(z),np.log1p(rows-start)/3,np.log1p(age)/3,seen/3,role))
    return torch.tensor(f,device='cuda'),torch.tensor(ctx,dtype=torch.float32,device='cuda'),torch.tensor(valid,device='cuda'),group
class Evidence(nn.Module):
    def __init__(self):
        super().__init__();self.reconstruct=nn.Sequential(nn.Linear(22,96),nn.LayerNorm(96),nn.GELU(),nn.Linear(96,2*D))
        self.project=nn.Sequential(nn.Linear(2*D,128),nn.LayerNorm(128),nn.GELU(),nn.Dropout(.15),nn.Linear(128,64))
        self.c=nn.Sequential(nn.Linear(22,64),nn.LayerNorm(64),nn.GELU())
        self.fuse=nn.Sequential(nn.Linear(64*3,112),nn.LayerNorm(112),nn.GELU(),nn.Dropout(.18),nn.Linear(112,9))
        self.text=nn.Linear(64,9)
    def forward(self,x,c):
        expected=self.reconstruct(c);d=self.project(x-expected.detach());base=self.c(c)
        h=self.fuse(torch.cat((base,d,base*d),1));zero=self.project(torch.zeros_like(x));ref=self.fuse(torch.cat((base,zero,base*zero),1))
        return expected,self.text(base),h-ref
def train():
    m=loadmeta('train');d=loadmeta('dev');assert not set(m['groups'])&set(d['groups'])
    with np.load('teacher_sample.npz') as f:rows=f['index'];z=f['logits']
    x,c,ok,g=prepare('train',m,rows,z);y=torch.tensor(m['y'][g],device='cuda').float();teacher=torch.tensor(z,device='cuda').float()
    part=m['partition'][g];fit=np.flatnonzero((part>=2)&ok.cpu().numpy());hold=np.flatnonzero((part==1)&ok.cpu().numpy())
    mu=x[fit].mean(0);sd=x[fit].std(0).clamp_min(.015);x=(x-mu)/sd;torch.manual_seed(7423);rng=np.random.default_rng(7423)
    net=Evidence().cuda();opt=torch.optim.AdamW(net.parameters(),lr=.0008,weight_decay=.04);best=1e6;epoch=0
    def objective(ids):
        a=x[ids];b=c[ids];yy=y[ids];expected,text,diff=net(a,b)
        # The learned audio correction is conditional on the identical text teacher in all splits.
        plain=teacher[ids]+text;pred=plain+diff
        return F.binary_cross_entropy_with_logits(pred,yy)+.45*F.binary_cross_entropy_with_logits(plain,yy)+.13*F.smooth_l1_loss(expected,a)+.03*diff.square().mean()
    for ep in range(1,22):
        rng.shuffle(fit);net.train()
        for j in range(0,len(fit),512):
            ids=fit[j:j+512];opt.zero_grad(set_to_none=True);loss=objective(ids);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
        net.eval()
        with torch.no_grad():q=sum(float(objective(ids))*len(ids) for ids in np.array_split(hold,12))/len(hold)
        if q<best-.00015:
            best=q;epoch=ep;torch.save(dict(state=net.state_dict(),mean=mu,sd=sd,epoch=ep,loss=q,rev=REV),'wave_expert.pt')
        if ep>=epoch+3:break
    print('WavLM residual Train holdout',epoch,best,len(fit),len(hold),flush=True)
@torch.inference_mode()
def opinion(s,m,p):
    st=torch.load('wave_expert.pt',weights_only=True);assert st['rev']==REV
    net=Evidence().cuda().eval();net.load_state_dict(st['state'])
    z=np.load('teacher_'+s+'.npy');x,c,valid,_=prepare(s,m,np.arange(len(p)),z)
    x=(x-st['mean'])/st['sd'];d=[]
    for j in range(0,len(x),4096):
        _,_,u=net(x[j:j+4096],c[j:j+4096]);d.append((u*valid[j:j+4096,None]).cpu().numpy())
    return np.concatenate(d),z
def mix(p,d,z,c):
    mode,w=c
    if mode=='concordant':support=np.clip(.5+2*np.sign(d)*(sigmoid(z)-p),0,1)
    elif mode=='subtle':support=np.exp(-abs(z)/3)
    elif mode=='positive':support=(d>0)
    else:support=1.
    return sigmoid(logit(p)+w*np.clip(d,-1.8,1.8)*support)
def main():
    s=sys.argv[1];m=loadmeta(s);p=np.load(s+'_anchor.npy');n='wave_expert'
    assert 'L4' in torch.cuda.get_device_name()
    if s=='dev':train()
    else:
        j=json.loads(Path(n+'_decision.json').read_text());assert 'y' not in m and j['selection']['passed'] and digest(n+'.pt')==j['weights']
    d,z=opinion(s,m,p);np.save(n+'_'+s+'_delta.npy',d)
    if s=='validation':np.save(n+'_validation.npy',mix(p,d,z,j['selection']['config']));return
    fold=m['partition'];h=np.array([gh('wavlm-evidence:'+str(g))%3 for g in m['groups']]);old=score(m,p)[0];opts=[]
    for mode in ('all','concordant','subtle','positive'):
        for w in (.12,.30,.60):
            c=(mode,w);diff=score(m,mix(p,d,z,c))[0]-old;means=[diff[(h!=0)&(fold==k)].mean() for k in range(3)]
            opts.append((.65*min(means)+.35*np.mean(means),c))
    _,c=max(opts);Path(n+'_pre_audit.json').write_text(json.dumps(c));q=mix(p,d,z,c);r=report(m,p,q)
    dev_gain=score(m,q)[0]-old;held=float(dev_gain[h==0].mean())
    j=dict(name=n,selection=dict(passed=bool(pass_gate(r)),threshold=.5,config=c,dev=r),held=held,weights=digest(n+'.pt'),code_sha=digest(__file__),preaudit_sha=digest(n+'_pre_audit.json'))
    Path(n+'_decision.json').write_text(json.dumps(j,indent=2));print(n,r,held,j['selection']['passed'],flush=True)
    if j['selection']['passed']:np.save(n+'_dev.npy',q)
if __name__=='__main__':main()
