from pathlib import Path
import torch
from m4.text_model import PrefixClassifier
from m4.text_preprocess import build_prefix,encode_utterance,load_tokenizer

class TextMember:
    def __init__(self,weights,base,device):
        ck=torch.load(weights,map_location='cpu',weights_only=False)
        args=ck['args']
        self.device=device
        self.tok=load_tokenizer(base)
        self.bos=self.tok.bos_token_id if self.tok.bos_token_id is not None else self.tok.cls_token_id
        self.sep=self.tok.eos_token_id if self.tok.eos_token_id is not None else self.tok.sep_token_id
        self.max_len=int(args['max_len'])
        self.model=PrefixClassifier(base,dropout=float(args['dropout']),load_weights=False,head=args.get('head','mean'))
        self.model.load_state_dict(ck['model'],strict=True)
        self.model.to(device).eval()
        self.reset()
    def reset(self):
        self.history=[]
    @torch.inference_mode()
    def step_probs(self,utt):
        self.history.append(encode_utterance(self.tok,utt.speaker,utt.text))
        ids=build_prefix(self.history,self.bos,self.sep,self.max_len)
        x=torch.tensor([ids],device=self.device)
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=x.is_cuda):
            logits=self.model(x,torch.ones_like(x))
        return logits.float().sigmoid().flatten().cpu().numpy()
