"""Text-only, label-specific token attention with document-level supervision."""
from __future__ import annotations

import math
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset
from transformers import AutoConfig, AutoModel


class EvidenceModel(nn.Module):
    def __init__(self, model_name, num_labels=9, head="attention", freeze_layers=6,
                 pretrained=True, encoder_config=None):
        super().__init__()
        config = AutoConfig.from_pretrained(model_name) if encoder_config is None else AutoConfig.for_model(
            encoder_config["model_type"], **{k: v for k, v in encoder_config.items() if k != "model_type"})
        self.encoder = AutoModel.from_pretrained(model_name, config=config) if pretrained else AutoModel.from_config(config)
        self.encoder.config.use_cache = False
        hidden = config.hidden_size
        self.head = head
        self.norm = nn.LayerNorm(hidden)
        self.attention = nn.Sequential(nn.Linear(hidden, 128), nn.Tanh(), nn.Linear(128, num_labels, bias=False))
        self.label_weight = nn.Parameter(torch.empty(num_labels, hidden))
        nn.init.normal_(self.label_weight, std=0.02)
        self.label_bias = nn.Parameter(torch.zeros(num_labels))
        self.cls = nn.Linear(hidden, num_labels)
        self.dropouts = nn.ModuleList([nn.Dropout(p) for p in (0.1, 0.2, 0.3)])
        if freeze_layers:
            for parameter in self.encoder.embeddings.parameters():
                parameter.requires_grad = False
            for layer in self.encoder.encoder.layer[:freeze_layers]:
                for parameter in layer.parameters():
                    parameter.requires_grad = False

    def forward(self, inputs, mapping, document_count):
        hidden = self.encoder(**inputs).last_hidden_state
        hidden = self.norm(hidden)
        cls = hidden[:, 0]
        if self.head == "attention":
            # Mask padding, but retain all transcript tokens (including rare long-call chunks).
            scores = self.attention(hidden).float().masked_fill(~inputs["attention_mask"].bool().unsqueeze(-1), -1e4)
            weight = scores.softmax(dim=1).to(hidden.dtype)
            evidence = torch.einsum("btl,bth->blh", weight, hidden)
            outputs = [torch.einsum("blh,lh->bl", drop(evidence), self.label_weight) + self.label_bias
                       + 0.5 * self.cls(drop(cls)) for drop in self.dropouts]
        else:
            outputs = [self.cls(drop(cls)) for drop in self.dropouts]
        chunks = torch.stack(outputs).mean(0).float()
        # Smooth max sends gradients to multiple chunks instead of only one winning chunk.
        return torch.stack([torch.logsumexp(chunks[mapping == i], dim=0)
                            - math.log(int((mapping == i).sum())) for i in range(document_count)])


class TextDocuments(Dataset):
    def __init__(self, tokenizer, texts, labels, max_length=512, stride=96):
        encoded = tokenizer(list(texts), truncation=True, max_length=max_length, stride=stride,
                            return_overflowing_tokens=True, padding=False)
        mapping = encoded.pop("overflow_to_sample_mapping")
        self.groups = [[] for _ in texts]
        for i, document in enumerate(mapping):
            self.groups[document].append({key: values[i] for key, values in encoded.items()})
        self.labels = np.asarray(labels, dtype=np.float32)
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.groups)

    def __getitem__(self, i):
        return self.groups[i], self.labels[i]

    def collate(self, batch):
        chunks = [chunk for group, _ in batch for chunk in group]
        encoded = self.tokenizer.pad(chunks, padding=True, pad_to_multiple_of=8, return_tensors="pt")
        mapping = torch.repeat_interleave(torch.arange(len(batch)), torch.tensor([len(group) for group, _ in batch]))
        return dict(encoded), mapping, torch.tensor(np.stack([target for _, target in batch]))
