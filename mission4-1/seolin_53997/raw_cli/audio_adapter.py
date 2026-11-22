import math
import numpy as np
from m4.audio_preprocess import _bandpass,_notch
import pathlib
import pickle
import sys
import torch
from transformers import HubertModel
sys.path.insert(0,'mission4-1/jeongran2/notebooks')
from train_audio_probe import AudioProbe

class WindowsCheckpointUnpickler(pickle.Unpickler):
    def find_class(self,module,name):
        if module in ('pathlib','pathlib._local') and name=='WindowsPath':
            return pathlib.PureWindowsPath
        return super().find_class(module,name)

class AudioMember:
    def __init__(self,weights,base,device):
        original=pickle.Unpickler
        try:
            pickle.Unpickler=WindowsCheckpointUnpickler
            ck=torch.load(weights,map_location='cpu',weights_only=False)
        finally:
            pickle.Unpickler=original
        args=ck['args']
        assert not args['frame_dir'] and not args.get('offset_dirs') and not args['spk_norm']
        self.device=device
        self.encoder=HubertModel.from_pretrained(base).to(device,torch.bfloat16).eval()
        self.model=AudioProbe(4,1024,args['hidden'],args['dropout'],head=args['head'])
        self.model.load_state_dict(ck['model'],strict=True)
        self.model.to(device).eval()
        self.reset()

    def reset(self):
        self.state=None

    @torch.inference_mode()
    def step_probs(self,utt):
        wave=utt.audio[:480000]
        # Apply the published filter only to the current, already received utterance.
        if len(wave)>=8:
            wave=_notch(_bandpass(wave,16000),16000).astype(np.float32)
        samples=torch.as_tensor(wave,device=self.device)
        x=torch.zeros((1,max(8000,len(samples))),device=self.device)
        mask=torch.zeros_like(x,dtype=torch.long)
        x[0,:len(samples)]=samples
        mask[0,:max(1,len(samples))]=1
        hs=self.encoder(x.bfloat16(),attention_mask=mask,output_hidden_states=True).hidden_states
        fm=self.encoder._get_feature_vector_attention_mask(hs[0].size(1),mask).unsqueeze(-1)
        feat=torch.stack([(hs[k].float()*fm).sum(1)/fm.sum(1).clamp_min(1) for k in (6,12,18,24)],1).half().float()
        h=self.model.norm((feat*self.model.layer_w.softmax(0)[None,:,None]).sum(1))
        speaker=torch.tensor([utt.speaker],device=self.device)
        duration=torch.tensor([[math.log1p(max(0,utt.end_ms-utt.start_ms)/1000)]],device=self.device)
        x=torch.relu(self.model.proj(h)+self.model.spk(speaker)+self.model.dur(duration))
        y,self.state=self.model.gru(x[:,None],self.state)
        return self.model.head(y).sigmoid().flatten().cpu().numpy()
