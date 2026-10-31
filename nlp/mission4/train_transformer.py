"""Shared encoder training with atomic checkpoints and batch-boundary resume."""
from __future__ import annotations
import argparse
import json
import math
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
from model_code import choose_device,create_pretrained,save_model,load_model
from prepare import dump_json
from text_features import CLASSES
from training_state import (run_signature,validate_resume,epoch_batches,accumulation_window,
                            restore_rng,save_training_state)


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
    for key in ['epochs','prefixes_per_call','batch_size','gradient_accumulation_steps','save_every_steps','save_every_seconds']:
        if getattr(args,key)<1:raise ValueError(f'{key} must be positive.')
    out=Path(args.output_dir);out.mkdir(parents=True,exist_ok=True)
    last=out/'last_training.pt'
    if args.resume and not last.exists():raise FileNotFoundError(f'No resumable checkpoint: {last}')
    if not args.resume and any((out/name).exists() for name in ['model.pt','last_training.pt','run_config.json']):
        raise FileExistsError('Use --resume for an existing checkpoint or a new output_dir.')
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(min(torch.get_num_threads(),4))
    device=choose_device(args.device)
    train_calls=load_split(args.data_dir,'train',args.max_train_rows)
    dev_calls=load_split(args.data_dir,'dev',args.max_eval_rows)
    for key in ['label_file','record_key','content_sha256']:
        if {c[key] for c in train_calls}&{c[key] for c in dev_calls}:raise ValueError('Train/dev overlap')
    provenance=dict(model_name=args.model_name,revision=args.revision,seed=args.seed,classes=CLASSES,
        train_source='Training/train',selection_source='Training/dev',
        split_manifest_sha256=sha256(Path(args.data_dir)/'split_manifest.csv'),
        train_sha256=sha256(Path(args.data_dir)/'train.jsonl'),dev_sha256=sha256(Path(args.data_dir)/'dev.jsonl'),
        train_calls=len(train_calls),dev_calls=len(dev_calls),subset=bool(args.max_train_rows or args.max_eval_rows))
    signature=run_signature(args,provenance)
    resume_state=None
    if args.resume:
        payload=torch.load(last,map_location='cpu',weights_only=True)
        resume_state=payload.pop('training_state')
        validate_resume(resume_state['signature'],signature)
        model,tokenizer,metadata=load_model(last,device,payload=payload)
        del payload,metadata
        print(f"Resume: epoch {resume_state['progress']['epoch']}, completed batches {resume_state['progress']['next_batch']}",flush=True)
    else:
        tokenizer,model=create_pretrained(args.model_name,args.pooling,args.local_files_only,args.revision)
        model.to(device)
    if args.gradient_checkpointing:model.backbone.gradient_checkpointing_enable()
    fit=PrefixDataset(train_calls,args.prefixes_per_call);dev=PrefixDataset(dev_calls)
    collate=PrefixCollator(tokenizer,args.max_length,args.stride)
    dev_loader=DataLoader(dev,batch_size=args.batch_size,shuffle=False,collate_fn=collate,
                          generator=torch.Generator().manual_seed(args.seed))
    counts=fit.targets.sum(axis=0)
    pos_weight=np.power((len(train_calls)-counts)/np.maximum(counts,1),args.pos_weight_power).clip(1,20)
    loss_fn=torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight,dtype=torch.float32,device=device),reduction='none')
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.learning_rate,weight_decay=args.weight_decay)
    batches_per_epoch=math.ceil(len(fit)/args.batch_size)
    total=args.epochs*math.ceil(batches_per_epoch/args.gradient_accumulation_steps)
    scheduler=get_linear_schedule_with_warmup(optimizer,int(total*args.warmup_ratio),total)
    progress=dict(epoch=1,next_batch=0,optimizer_steps=0,best=-1.,best_epoch=0,
                  history=[],elapsed_seconds=0.,loss_sum=0.,weight_sum=0.)
    if resume_state:
        progress=resume_state['progress']
        optimizer.load_state_dict(resume_state.pop('optimizer'))
        scheduler.load_state_dict(resume_state['scheduler'])
        restore_rng(resume_state['rng']);del resume_state
    else:
        dump_json(out/'run_config.json',vars(args));dump_json(out/'provenance.json',provenance)
        tokenizer.save_pretrained(out/'tokenizer')
    # Rebuild the log from the last committed checkpoint after an interrupted write.
    (out/'history.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in progress['history']))
    started=time.monotonic();previous_elapsed=progress['elapsed_seconds'];last_saved_at=started

    def checkpoint():
        nonlocal last_saved_at
        progress['elapsed_seconds']=previous_elapsed+time.monotonic()-started
        save_training_state(last,model,args,provenance,optimizer,scheduler,signature,progress)
        last_saved_at=time.monotonic()
        print(f"Saved restart point: epoch {progress['epoch']} batch {progress['next_batch']}",flush=True)

    if not args.resume:checkpoint()
    offsets=np.r_[0,np.cumsum([len(c['utterances']) for c in dev_calls])]
    try:
        for epoch in range(progress['epoch'],args.epochs+1):
            start_batch=progress['next_batch']
            if start_batch!=batches_per_epoch and start_batch%args.gradient_accumulation_steps:
                raise ValueError('Checkpoint is not at an optimizer update boundary.')
            batches=epoch_batches(len(fit),args.batch_size,args.seed,epoch,start_batch)
            loader=DataLoader(fit,batch_sampler=batches,collate_fn=collate,
                              generator=torch.Generator().manual_seed(args.seed+epoch))
            model.train();optimizer.zero_grad(set_to_none=True)
            for step,batch in enumerate(loader,start_batch+1):
                logits=model({k:v.to(device) for k,v in batch['inputs'].items()},batch['mapping'].to(device))
                weights=batch['weights'].to(device)
                losses=loss_fn(logits,batch['labels'].to(device)).mean(dim=1)
                loss=(losses*weights).mean()
                if not torch.isfinite(loss):raise FloatingPointError('Non-finite training loss')
                window,update=accumulation_window(step,batches_per_epoch,args.gradient_accumulation_steps)
                (loss/window).backward()
                progress['loss_sum']+=float((losses.detach()*weights).sum())
                progress['weight_sum']+=float(weights.sum())
                if update:
                    torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
                    optimizer.step();scheduler.step();optimizer.zero_grad(set_to_none=True)
                    progress['optimizer_steps']+=1;progress['next_batch']=step
                    if (progress['optimizer_steps']%args.save_every_steps==0
                            or time.monotonic()-last_saved_at>=args.save_every_seconds):checkpoint()
                if step==1 or step%100==0 or step==batches_per_epoch:
                    print(f"epoch {epoch}/{args.epochs} batch {step}/{batches_per_epoch} loss={progress['loss_sum']/progress['weight_sum']:.5f}",flush=True)
            # Save before full dev evaluation too, so a shutdown doesn't repeat fitting.
            checkpoint()
            probs=infer_probabilities(model,dev_loader,device)
            metric=score41(dict(probabilities=probs,offsets=offsets,gold=dev.targets),0.5)
            event=dict(epoch=epoch,train_loss=progress['loss_sum']/progress['weight_sum'],
                       dev_mission41_fixed05=metric,
                       elapsed_seconds=round(previous_elapsed+time.monotonic()-started,2))
            progress['history'].append(event);print(event,flush=True)
            if metric>progress['best']:
                progress['best']=metric;progress['best_epoch']=epoch
                save_model(out/'model.pt',model,tokenizer,args,provenance|{'best_epoch':epoch})
            progress.update(epoch=epoch+1,next_batch=0,loss_sum=0.,weight_sum=0.)
            checkpoint()
            (out/'history.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in progress['history']))
    except KeyboardInterrupt:
        print(f'Interrupted. Last complete checkpoint is preserved at {last}; restart with --resume.',flush=True)
        raise
    if not (out/'model.pt').exists():raise FileNotFoundError('Best checkpoint is missing; cannot finish.')
    dump_json(out/'training_summary.json',dict(best_epoch=progress['best_epoch'],
        best_dev_mission41_fixed05=progress['best'],history=progress['history'],
        subset=provenance['subset'],note='Epoch/policy selection uses Training/dev only.'))
    return out/'model.pt'


if __name__=='__main__':
    train(add_training_arguments(argparse.ArgumentParser(description=__doc__)).parse_args())
