"""Mission 4 common encoder training. Change --model_name and --output_dir only."""
from __future__ import annotations
import argparse
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

from config import add_training_arguments
from data_utils import PrefixDataset,PrefixCollator,load_split,sha256
from metrics import score41
from model_code import choose_device,create_pretrained,save_model
from prepare import dump_json
from text_features import CLASSES


def infer_probabilities(model,loader,device):
    model.eval();result=np.zeros((len(loader.dataset),9),dtype=np.float32)
    with torch.inference_mode():
        for batch in loader:
            logits=model({k:v.to(device) for k,v in batch['inputs'].items()},batch['mapping'].to(device))
            p=logits.sigmoid().cpu().numpy()
            if not np.isfinite(p).all():raise FloatingPointError('Non-finite evaluation probability')
            result[batch['rows']]=p
    return result


def train(args):
    if args.epochs<1 or args.prefixes_per_call<1 or args.batch_size<1:raise ValueError('Positive epochs, prefixes and batch_size required.')
    out=Path(args.output_dir);out.mkdir(parents=True,exist_ok=True)
    if (out/'model.pt').exists():raise FileExistsError('Use a new output_dir; an existing model will not be overwritten.')
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(min(torch.get_num_threads(),4))
    device=choose_device(args.device)
    train_calls=load_split(args.data_dir,'train',args.max_train_rows)
    dev_calls=load_split(args.data_dir,'dev',args.max_eval_rows)
    for key in ['label_file','record_key','content_sha256']:
        if {c[key] for c in train_calls}&{c[key] for c in dev_calls}:raise ValueError('Train/dev overlap')
    tokenizer,model=create_pretrained(args.model_name,args.pooling,args.local_files_only)
    if args.gradient_checkpointing:model.backbone.gradient_checkpointing_enable()
    model.to(device)
    fit=PrefixDataset(train_calls,args.prefixes_per_call);dev=PrefixDataset(dev_calls)
    collate=PrefixCollator(tokenizer,args.max_length,args.stride)
    generator=torch.Generator().manual_seed(args.seed)
    loader=DataLoader(fit,batch_size=args.batch_size,shuffle=True,collate_fn=collate,generator=generator)
    dev_loader=DataLoader(dev,batch_size=args.batch_size,shuffle=False,collate_fn=collate)
    counts=fit.targets.sum(axis=0)
    pos_weight=np.power((len(train_calls)-counts)/np.maximum(counts,1),args.pos_weight_power).clip(1,20)
    loss_fn=torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight,dtype=torch.float32,device=device),reduction='none')
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.learning_rate,weight_decay=args.weight_decay)
    total=args.epochs*len(loader)
    scheduler=get_linear_schedule_with_warmup(optimizer,int(total*args.warmup_ratio),total)
    provenance=dict(model_name=args.model_name,seed=args.seed,classes=CLASSES,
        train_source='Training/train',selection_source='Training/dev',
        split_manifest_sha256=sha256(Path(args.data_dir)/'split_manifest.csv'),
        train_sha256=sha256(Path(args.data_dir)/'train.jsonl'),dev_sha256=sha256(Path(args.data_dir)/'dev.jsonl'),
        train_calls=len(train_calls),dev_calls=len(dev_calls),subset=bool(args.max_train_rows or args.max_eval_rows))
    dump_json(out/'run_config.json',vars(args));dump_json(out/'provenance.json',provenance)
    best=-1;best_epoch=0;start=time.time();history=[]
    offsets=np.r_[0,np.cumsum([len(c['utterances']) for c in dev_calls])]
    with (out/'history.jsonl').open('w',encoding='utf-8') as log:
        for epoch in range(1,args.epochs+1):
            model.train();loss_sum=0;weight_sum=0
            for step,batch in enumerate(loader,1):
                optimizer.zero_grad(set_to_none=True)
                logits=model({k:v.to(device) for k,v in batch['inputs'].items()},batch['mapping'].to(device))
                weights=batch['weights'].to(device)
                losses=loss_fn(logits,batch['labels'].to(device)).mean(dim=1)
                loss=(losses*weights).mean()
                if not torch.isfinite(loss):raise FloatingPointError('Non-finite training loss')
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
                optimizer.step();scheduler.step()
                loss_sum+=float((losses.detach()*weights).sum());weight_sum+=float(weights.sum())
                if step%100==0 or step==len(loader):
                    print(f'epoch {epoch}/{args.epochs} batch {step}/{len(loader)} loss={loss_sum/weight_sum:.5f}',flush=True)
            probs=infer_probabilities(model,dev_loader,device)
            metric=score41(dict(probabilities=probs,offsets=offsets,gold=dev.targets),0.5)
            event=dict(epoch=epoch,train_loss=loss_sum/weight_sum,dev_mission41_fixed05=metric,
                       elapsed_seconds=round(time.time()-start,2))
            history.append(event);log.write(json.dumps(event)+'\n');log.flush();print(event,flush=True)
            if metric>best:
                best=metric;best_epoch=epoch
                save_model(out/'model.pt',model,tokenizer,args,provenance|{'best_epoch':epoch})
    dump_json(out/'training_summary.json',dict(best_epoch=best_epoch,best_dev_mission41_fixed05=best,history=history,
        subset=provenance['subset'],note='Epoch selection used Training/dev only. Full Validation has not been read.'))
    return out/'model.pt'


if __name__=='__main__':
    train(add_training_arguments(argparse.ArgumentParser(description=__doc__)).parse_args())
