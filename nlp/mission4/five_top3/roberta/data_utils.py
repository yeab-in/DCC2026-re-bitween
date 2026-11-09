"""Shared prefix dataset, chunk collation, split integrity and probability interchange."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from prepare import read_calls, dump_json
from text_features import CLASSES, clean_text


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def load_split(data_dir, split, limit=None):
    data_dir=Path(data_dir)
    audit=json.loads((data_dir/'audit.json').read_text())
    if sha256(data_dir/'split_manifest.csv')!=audit['split_manifest_sha256']:
        raise ValueError('The shared split manifest changed.')
    if split in audit.get('dataset_sha256',{}) and sha256(data_dir/f'{split}.jsonl')!=audit['dataset_sha256'][split]:
        raise ValueError(f'The shared {split} data changed.')
    calls=read_calls(data_dir/f'{split}.jsonl')
    expected='Validation' if split=='validation' else 'Training'
    if not calls or any(c['source_split']!=expected for c in calls):
        raise ValueError(f'Wrong source data in {split}')
    if len(calls)!=audit['splits'][split]['calls']:
        raise ValueError(f'Prepared call count changed: {split}')
    return calls[:limit] if limit else calls


def format_turn(text,speaker):
    role={0:'119대원',1:'신고자'}.get(int(speaker),'미상')
    return f'[{role}] {clean_text(text)}'


class PrefixDataset(Dataset):
    """Only the prefix ending at a given step becomes a model input."""
    def __init__(self,calls,prefixes_per_call=None):
        self.calls=calls
        self.targets=np.array([[int(c in sample['labels']) for c in CLASSES] for sample in calls],dtype=np.float32)
        self.turns=[[format_turn(u['text'],u['speaker']) for u in c['utterances']] for c in calls]
        self.rows=[];counts=[]
        for i,turns in enumerate(self.turns):
            steps=np.arange(len(turns)) if prefixes_per_call is None else np.unique(np.linspace(0,len(turns)-1,min(len(turns),prefixes_per_call),dtype=int))
            counts.append(len(steps));self.rows.extend((i,int(t)) for t in steps)
        self.call_weights=len(self.rows)/len(calls)/np.asarray(counts,dtype=np.float32)

    def __len__(self):return len(self.rows)

    def __getitem__(self,index):
        call,step=self.rows[index]
        return dict(text='\n'.join(self.turns[call][:step+1]),label=self.targets[call],
                    weight=float(self.call_weights[call]),row=index,call=call,step=step+1)


class PrefixCollator:
    def __init__(self,tokenizer,max_length,stride,pad_to_multiple_of=None):
        specials=tokenizer.num_special_tokens_to_add(pair=False)
        if not 0<=stride<max_length-specials:
            raise ValueError('stride must be smaller than usable max_length.')
        self.tokenizer=tokenizer;self.max_length=max_length;self.stride=stride
        self.pad_to_multiple_of=pad_to_multiple_of

    def __call__(self,items):
        encoded=self.tokenizer([x['text'] for x in items],padding=True,truncation=True,
            max_length=self.max_length,stride=self.stride,pad_to_multiple_of=self.pad_to_multiple_of,return_overflowing_tokens=True,return_tensors='pt')
        mapping=encoded.pop('overflow_to_sample_mapping')
        return dict(inputs=dict(encoded),mapping=mapping,
                    labels=torch.tensor(np.array([x['label'] for x in items])),
                    weights=torch.tensor([x['weight'] for x in items],dtype=torch.float32),
                    rows=np.array([x['row'] for x in items]))


def save_probabilities(path, probabilities, calls, checkpoint, source_file, subset=False):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    lengths=[len(c['utterances']) for c in calls]
    cache=dict(probabilities=np.asarray(probabilities,dtype=np.float32),
        offsets=np.r_[0,np.cumsum(lengths)], label_files=np.array([c['label_file'] for c in calls]),
        gold=np.array([[int(label in c['labels']) for label in CLASSES] for c in calls],dtype=np.uint8),
        classes=np.array(CLASSES))
    validate_cache(cache)
    np.savez_compressed(path,**cache)
    dump_json(path.with_suffix('.meta.json'),dict(checkpoint_sha256=sha256(checkpoint),data_sha256=sha256(source_file),
        subset=bool(subset),calls=len(calls),steps=len(probabilities)))
    return cache


def validate_cache(c):
    p,o,n,g=(c[k] for k in ['probabilities','offsets','label_files','gold'])
    if list(c['classes'])!=CLASSES:raise ValueError('Class order mismatch')
    if p.shape!=(int(o[-1]),9) or not np.isfinite(p).all() or np.any((p<0)|(p>1)):raise ValueError('Invalid probabilities')
    if len(o)!=len(n)+1 or o[0]!=0 or np.any(np.diff(o)<=0):raise ValueError('Invalid offsets')
    if len(set(n))!=len(n) or g.shape!=(len(n),9) or not np.isin(g,[0,1]).all():raise ValueError('Invalid names/labels')


def load_probabilities(path,checkpoint=None,source_file=None):
    path=Path(path)
    with np.load(path,allow_pickle=False) as z:c={k:z[k] for k in z.files}
    validate_cache(c)
    meta=json.loads(path.with_suffix('.meta.json').read_text())
    for name,p in [('checkpoint_sha256',checkpoint),('data_sha256',source_file)]:
        if p and meta[name]!=sha256(p):raise ValueError('Stale probability cache')
    return c,meta
