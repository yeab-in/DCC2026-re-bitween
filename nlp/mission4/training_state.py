"""Restart contracts and checkpoints. This module never starts model training."""
from __future__ import annotations
import random
import numpy as np
import torch
from model_code import model_payload, atomic_torch_save


def run_signature(args,provenance):
    # Changing a device/location is allowed; changing the experiment is not.
    keys=['model_name','revision','epochs','batch_size','max_length','stride','pooling',
          'learning_rate','weight_decay','warmup_ratio','prefixes_per_call',
          'pos_weight_power','seed','gradient_checkpointing','gradient_accumulation_steps']
    return {'settings':{key:getattr(args,key,None) for key in keys},
            'data':{key:provenance[key] for key in ['train_sha256','dev_sha256',
                    'split_manifest_sha256','train_calls','dev_calls','subset']}}


def validate_resume(saved,current):
    if saved!=current:
        raise ValueError('Resume configuration/data changed; use the original settings or a new output_dir.')


def epoch_batches(size,batch_size,seed,epoch,start_batch=0):
    """Rebuild the same shuffle without touching training/dropout RNG state."""
    generator=torch.Generator().manual_seed(seed+epoch)
    order=torch.randperm(size,generator=generator).tolist()
    batches=[order[i:i+batch_size] for i in range(0,size,batch_size)]
    if not 0<=start_batch<=len(batches):raise ValueError('Invalid resume batch offset')
    return batches[start_batch:]


def accumulation_window(step,total_batches,accumulation_steps):
    """One-based batch index; partial last accumulation window gets full weight."""
    start=((step-1)//accumulation_steps)*accumulation_steps
    size=min(accumulation_steps,total_batches-start)
    return size,step%accumulation_steps==0 or step==total_batches


def rng_state():
    state=np.random.get_state()
    result={'python':random.getstate(),'numpy':[state[0],state[1].tolist(),state[2],state[3],state[4]],
            'torch':torch.get_rng_state()}
    if torch.cuda.is_available():result['cuda']=torch.cuda.get_rng_state_all()
    if torch.backends.mps.is_available():result['mps']=torch.mps.get_rng_state()
    return result


def restore_rng(state):
    random.setstate(state['python'])
    n=state['numpy'];np.random.set_state((n[0],np.asarray(n[1],dtype=np.uint32),n[2],n[3],n[4]))
    torch.set_rng_state(state['torch'])
    if 'cuda' in state and torch.cuda.is_available():torch.cuda.set_rng_state_all(state['cuda'])
    if 'mps' in state and torch.backends.mps.is_available():torch.mps.set_rng_state(state['mps'])


def save_training_state(path,model,args,provenance,optimizer,scheduler,signature,progress):
    # Call only after an optimizer update, never with partially accumulated gradients.
    payload=model_payload(model,args,provenance)
    payload['training_state']={'version':1,'signature':signature,'progress':dict(progress),
                               'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),
                               'rng':rng_state()}
    atomic_torch_save(payload,path)
