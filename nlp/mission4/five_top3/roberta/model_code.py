"""One Hugging Face encoder adapter shared by every model_name experiment."""
from __future__ import annotations
import json
from contextlib import nullcontext
import os
from pathlib import Path
import numpy as np
import torch
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer
from data_utils import PrefixCollator, format_turn
from policy import HaltPolicy, decode
from text_features import CLASSES, PREPROCESS_VERSION


def choose_device(requested):
    if requested=='auto':
        requested='cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    return torch.device(requested)


class SymptomModel(nn.Module):
    def __init__(self,backbone,pooling='max'):
        super().__init__()
        if backbone.config.is_encoder_decoder:
            raise ValueError('Use an encoder backbone (BERT/RoBERTa/ELECTRA/etc.), not an encoder-decoder model.')
        self.backbone=backbone
        hidden=getattr(backbone.config,'hidden_size',None)
        if hidden is None:raise ValueError('Backbone must expose hidden_size and last_hidden_state.')
        self.classifier=nn.Linear(hidden,len(CLASSES));self.pooling=pooling

    def chunk_logits(self,inputs):
        hidden=self.backbone(**inputs).last_hidden_state
        # Keep the small pooling/classification head FP32 while the encoder uses AMP.
        with torch.autocast('cuda',enabled=False) if hidden.device.type=='cuda' else nullcontext():
            hidden=hidden.float()
            mask=inputs['attention_mask'].unsqueeze(-1).to(hidden.dtype)
            pooled=(hidden*mask).sum(dim=1)/mask.sum(dim=1).clamp_min(1)
            chunk_logits=self.classifier(pooled)
        return chunk_logits

    def pool_chunks(self,chunk_logits,mapping):
        # All chunks of the observed prefix participate in both training and inference.
        return torch.stack([chunk_logits[mapping==i].amax(dim=0) if self.pooling=='max'
                            else chunk_logits[mapping==i].mean(dim=0)
                            for i in range(int(mapping.max().item())+1)])


    def forward(self,inputs,mapping):
        return self.pool_chunks(self.chunk_logits(inputs),mapping)


def create_pretrained(model_name,pooling,local_files_only=False,revision=None):
    tokenizer=AutoTokenizer.from_pretrained(model_name,use_fast=True,local_files_only=local_files_only,trust_remote_code=False,revision=revision)
    if not tokenizer.is_fast:raise ValueError('A fast tokenizer with overflow mapping is required.')
    backbone=AutoModel.from_pretrained(model_name,local_files_only=local_files_only,trust_remote_code=False,revision=revision)
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:raise ValueError('Tokenizer needs a pad token or EOS token.')
        tokenizer.pad_token=tokenizer.eos_token
    return tokenizer,SymptomModel(backbone,pooling)


def model_payload(model,args,provenance):
    # Primitive metadata + tensors only: safe, offline weights_only loading.
    return dict(format_version=1,classes=CLASSES,preprocess_version=PREPROCESS_VERSION,
        backbone_config=json.loads(model.backbone.config.to_json_string(use_diff=False)),
        state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},
        tokenizer_dir='tokenizer',settings=dict(max_length=args.max_length,stride=args.stride,pooling=args.pooling),
        provenance=provenance)


def atomic_torch_save(payload,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.tmp')
    with temporary.open('wb') as file:
        torch.save(payload,file);file.flush();os.fsync(file.fileno())
    os.replace(temporary,path)


def save_model(path,model,tokenizer,args,provenance):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tokenizer.save_pretrained(path.parent/'tokenizer')
    atomic_torch_save(model_payload(model,args,provenance),path)


def load_model(path,device='cpu',payload=None):
    path=Path(path)
    ckpt=payload if payload is not None else torch.load(path,map_location='cpu',weights_only=True)
    if ckpt['classes']!=CLASSES or ckpt['preprocess_version']!=PREPROCESS_VERSION:raise ValueError('Checkpoint contract differs.')
    cfg=dict(ckpt['backbone_config']);model_type=cfg.pop('model_type')
    config=AutoConfig.for_model(model_type,**cfg)
    model=SymptomModel(AutoModel.from_config(config,trust_remote_code=False),ckpt['settings']['pooling'])
    model.load_state_dict(ckpt['state_dict'],strict=True)
    tokenizer=AutoTokenizer.from_pretrained(path.parent/ckpt['tokenizer_dir'],local_files_only=True,trust_remote_code=False)
    model.to(device).eval()
    return model,tokenizer,ckpt


class StreamingPredictor:
    def __init__(self,ckpt_path,mission,device='cpu'):
        self.device=choose_device(device);self.mission=mission
        self.model,self.tokenizer,ckpt=load_model(ckpt_path,self.device)
        self.collate=PrefixCollator(self.tokenizer,ckpt['settings']['max_length'],ckpt['settings']['stride'])
        policy_path=Path(ckpt_path).parent/'policy.json'
        if not policy_path.exists():raise FileNotFoundError('Run tune_policy.py on Training/dev before inference.')
        self.recipe=json.loads(policy_path.read_text())
        from data_utils import sha256
        if self.recipe['checkpoint_sha256']!=sha256(ckpt_path):raise ValueError('Policy belongs to a different checkpoint.')
        self.reset()

    def reset(self):
        self.turns=[];self.last=[];self.halt=HaltPolicy(self.recipe['halt_policy'])

    def step(self,text,speaker):
        self.turns.append(format_turn(text,speaker))
        item=dict(text='\n'.join(self.turns),label=np.zeros(9),weight=1.0,row=0)
        batch=self.collate([item])
        with torch.inference_mode():
            logits=self.model({k:v.to(self.device) for k,v in batch['inputs'].items()},batch['mapping'].to(self.device))
            p=logits.sigmoid().cpu().numpy()[0]
        self.last=decode(p,self.recipe['thresholds'][self.mission])
        if self.mission=='4-1' or self.halt.observe(len(self.turns),p,self.last):return self.last
        return None

    def finalize(self):return list(self.last)
