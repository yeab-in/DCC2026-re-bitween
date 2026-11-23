"""Bounded gradient-boosted residuals on measured RoBERTa Training-prefix errors."""
import json
import numpy as np
import torch
import xgboost as xgb
from set_evidence import ROOT,ANCHOR,Calls,evaluate,logit
from train_pool import phrase_features

def vocab_features(split,d,table,ids):
    e=phrase_features(split,d,table,ids).cpu().numpy()
    sound=np.load('turnsound_'+split+'.npy').astype(np.float32)
    t=np.load('audio_timing_'+split+'.npy').astype(np.float32)
    r=d.roles.cpu().numpy()
    observed=(np.arange(len(r))-np.repeat(d.offsets[:-1],d.length)+1)
    past=np.zeros_like(sound)
    for a,b in zip(d.offsets[:-1],d.offsets[1:]):
        for role in (0,1):
            ix=np.arange(a,b)[r[a:b]==role]
            if len(ix):past[ix]=sound[ix].cumsum(0)/np.arange(1,len(ix)+1)[:,None]
    return np.column_stack((e,t,np.log1p(observed),r,sound[:,::3],(sound-past)[:,::3])).astype(np.float32)

def inputs(v,base):
    p=1/(1+np.exp(-np.clip(base,-12,12)))
    return np.column_stack((v,base,p,p.sum(1),p.max(1),(p>.5).sum(1),np.sort(p,axis=1)[:,-3:])).astype(np.float32)

def metric(z,y,call):
    f=z>=0
    row=(f&y).sum(1)/(f|y).sum(1).clip(1)
    ids,inv=np.unique(call,return_inverse=True)
    return (np.bincount(inv,row)/np.bincount(inv)).mean()

def train(tree_input,z,y,group,fold):
    fit=(fold>=2)&(fold<=5)
    audit=fold==1;stop=fold==0
    assert not set(group[fit]) & (set(group[audit])|set(group[stop]))
    count=np.bincount(group,minlength=group.max()+1)
    base=z>=0;models=[];directions=[]
    for k in range(9):
        others=base.copy();others[:,k]=False
        target=y.copy();target[:,k]=False
        union=(others|target).sum(1);hit=(others&target).sum(1)
        gain=1/(union+1)
        cost=np.where(union>0,hit/(union.clip(1)*(union+1)),1)
        weight=.32+2.5*np.where(y[:,k],gain,cost)
        weight*=4/count[group]
        dt=xgb.DMatrix(tree_input[fit],label=y[fit,k],base_margin=z[fit,k],weight=weight[fit])
        ds=xgb.DMatrix(tree_input[stop],label=y[stop,k],base_margin=z[stop,k],weight=weight[stop])
        p=dict(objective='binary:logistic',eval_metric='logloss',device='cuda',tree_method='hist',max_depth=4,
               eta=.055,subsample=.8,colsample_bytree=.8,min_child_weight=40,reg_lambda=20,max_delta_step=1,seed=1031+k)
        model=xgb.train(p,dt,num_boost_round=140,evals=[(ds,'train_stop')],early_stopping_rounds=18,verbose_eval=False)
        model.save_model(ROOT/f'utility_tree{k}.ubj')
        da=xgb.DMatrix(tree_input[audit],base_margin=z[audit,k])
        delta=model.predict(da,output_margin=True,iteration_range=(0,model.best_iteration+1))-z[audit,k]
        a=z[audit]; yy=y[audit]; gg=group[audit]
        reference=metric(a,yy,gg); route=[]
        for positive in (False,True):
            if not positive and k in (1,6):route.append(0.);continue
            change=np.maximum(delta,0) if positive else np.minimum(delta,0)
            adj=a.copy();adj[:,k]+=.7*change
            gains=[]
            for f in (0,1,2):
                m=(gg%3)==f
                gains.append(metric(adj[m],yy[m],gg[m])-metric(a[m],yy[m],gg[m]))
            route.append(1. if min(gains)>0 else (.5 if np.mean(gains)>0 and sum(g>0 for g in gains)>=2 else 0.))
        models.append(model);directions.append(route)
        print('tree',k,model.best_iteration,route,flush=True)
    return models,np.array(directions).T

def deltas(models,direction,v,base):
    tree_input=inputs(v,base)
    # A shared DMatrix leaves all observed audio, text and prefix features aligned.
    matrix=xgb.DMatrix(tree_input)
    delta=np.zeros_like(base)
    for k,model in enumerate(models):
        matrix.set_base_margin(base[:,k])
        d=model.predict(matrix,output_margin=True,iteration_range=(0,model.best_iteration+1))-base[:,k]
        delta[:,k]=np.clip(d,-2.5,0)*direction[0,k]+np.clip(d,0,2.5)*direction[1,k]
    return delta

def infer(split,data,models,direction,table,anchor):
    ids=np.arange(len(data.names))
    v=vocab_features(split,data,table,ids)
    first=deltas(models,direction,v,np.load('teacher_'+split+'.npy'))
    second=deltas(models,direction,v,logit(anchor).astype(np.float32))
    same=np.where(first*second>0,np.sign(first)*np.minimum(abs(first),abs(second)),0.)
    return dict(teacher=first,anchor=second,agree=same)

def main():
    assert 'L4' in torch.cuda.get_device_name()
    tr,dev=Calls('train.npz'),Calls('dev.npz')
    assert not set(tr.groups)&set(dev.groups)
    table=np.load(ROOT/'phrase_table.npy')
    ids=np.where(tr.fold<6)[0]
    v=vocab_features('train',tr,table,ids)
    with np.load('teacher_sample.npz') as cache:
        rr=cache['index'];z=cache['logits']
    group=np.searchsorted(tr.offsets[1:],rr,side='right')
    valid=tr.fold[group]<6
    rr=rr[valid];group=group[valid];z=z[valid]
    nets,directions=train(inputs(v[rr],z),z,tr.y[group],group,tr.fold[group])
    np.save(ROOT/'utility_directions.npy',directions)
    anchor=np.load(ANCHOR/'dev_pred.npy')
    delta=infer('dev',dev,nets,directions,table,anchor)
    rows=[]
    for kind,values in delta.items():
        for share in (.12,.3,.6):
            q=1/(1+np.exp(-(logit(anchor)+share*values)))
            r=evaluate(dev,q,anchor);rows.append(dict(kind=kind,share=share,report=r))
            print('utility',kind,share,r['candidate']['A'],r['improvement'],r['passed'],flush=True)
    (ROOT/'utility_dev.json').write_text(json.dumps(rows,indent=2))
    eligible=[(v['report']['candidate']['A'],i) for i,v in enumerate(rows) if v['report']['passed']]
    if not eligible:return
    a,i=max(eligible)
    prior=json.loads((ROOT/'final_selection.json').read_text())
    if prior['passed'] and prior['A']>=a:return
    kind,share=rows[i]['kind'],rows[i]['share']
    (ROOT/'final_selection.json').write_text(json.dumps(dict(passed=True,method='boosted_utility',A=a,kind=kind,share=share),indent=2))
    (ROOT/'results.json').write_text(json.dumps(rows[i]['report'],indent=2))
    np.save(ROOT/'dev_pred.npy',1/(1+np.exp(-(logit(anchor)+share*delta[kind]))))
    val=Calls('validation.npz');assert val.y is None and not set(val.groups)&(set(tr.groups)|set(dev.groups))
    vx=np.load(ANCHOR/'validation_pred.npy');out=infer('validation',val,nets,directions,table,vx)
    np.save(ROOT/'validation_pred.npy',1/(1+np.exp(-(logit(vx)+share*out[kind]))))
if __name__=='__main__':main()
