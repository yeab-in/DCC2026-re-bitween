"""Export every prefix probability using the same chunking as training/inference."""
import argparse
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from data_utils import PrefixDataset,PrefixCollator,load_split,save_probabilities
from model_code import choose_device,load_model
from train_transformer import infer_probabilities


def export(data_dir,checkpoint_dir,split,device='auto',batch_size=4,limit=None):
    out=Path(checkpoint_dir);device=choose_device(device)
    torch.set_num_threads(min(torch.get_num_threads(),4))
    model,tokenizer,ckpt=load_model(out/'model.pt',device)
    calls=load_split(data_dir,split,limit)
    settings=ckpt['settings']
    loader=DataLoader(PrefixDataset(calls),batch_size=batch_size,shuffle=False,
        collate_fn=PrefixCollator(tokenizer,settings['max_length'],settings['stride']))
    probs=infer_probabilities(model,loader,device)
    save_probabilities(out/f'probabilities/{split}.npz',probs,calls,out/'model.pt',
                       Path(data_dir)/f'{split}.jsonl',subset=bool(limit))
    print(f'{split}: {len(calls)} calls, {len(probs)} prefixes exported',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data_dir',required=True);p.add_argument('--checkpoint_dir',required=True)
    p.add_argument('--split',choices=['dev','validation'],default='dev')
    p.add_argument('--device',default='auto');p.add_argument('--batch_size',type=int,default=4)
    p.add_argument('--max_eval_rows',type=int)
    a=p.parse_args();export(a.data_dir,a.checkpoint_dir,a.split,a.device,a.batch_size,a.max_eval_rows)
