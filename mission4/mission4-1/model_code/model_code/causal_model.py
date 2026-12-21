"""Mission 4 causal 스트리밍 분류 모델: 디코더 LM(Kanana-1.5-2.1B, Llama-3 한국어 8B 등) + LoRA + 9-class 선형 헤드.

입력은 text_preprocess.build_call_sequence가 만든 통화 시퀀스와 발화 끝 위치다.
각 발화 끝 토큰의 마지막 층 hidden state -> 선형 헤드 -> 클래스별 logit.
causal attention이므로 i번째 끝 위치의 출력은 0~i번째 발화에만 의존한다.
(Label Supervised LLaMA Finetuning: 마지막 층 표현을 라벨 공간으로 사영하고 LoRA로 미세조정)
"""
import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel

NUM_CLASSES = 9
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def allow_explicit_head_dim():
    """transformers 5.x LlamaConfig 검사(hidden_size % num_heads == 0)를 head_dim 미지정 때만 적용한다.

    Kanana-1.5-2.1B는 hidden 1792, head 24 x head_dim 128로 head_dim을 명시한다. LlamaAttention은
    config.head_dim을 쓰므로 구조상 문제가 없지만, 5.x 검사가 이를 거부한다. 라이브러리는 수정하지 않고
    LlamaConfig의 해당 검사 함수만 교체한다. 토크나이저·모델 로딩 전에 호출한다.
    """
    from transformers.models.llama.configuration_llama import LlamaConfig

    def validate_architecture(self):
        if self.head_dim is None and self.hidden_size % self.num_attention_heads != 0:
            raise ValueError(f"hidden_size {self.hidden_size} % num_attention_heads {self.num_attention_heads} != 0")

    LlamaConfig.validate_architecture = validate_architecture
    LlamaConfig.__class_validators__ = [validate_architecture if v.__name__ == "validate_architecture" else v
                                        for v in LlamaConfig.__class_validators__]


class CausalStreamClassifier(nn.Module):
    def __init__(self, pretrained_dir: str, lora_r: int = 16, lora_alpha: int = 32, lora_dropout: float = 0.05,
                 head_dropout: float = 0.1, load_weights: bool = True, grad_ckpt: bool = False,
                 load_4bit: bool = False, device=None):
        """load_4bit: 사전학습 가중치를 NF4 4bit로 읽고 LoRA만 bf16으로 학습한다
        (QLoRA: Efficient Finetuning of Quantized LLMs). 8B 모델을 24GB GPU 한 장에 올리기 위해 쓴다.
        이때 device를 함께 넘긴다 (양자화 가중치는 로딩 시점에 GPU에 올린다)."""
        super().__init__()
        from peft import LoraConfig, get_peft_model
        allow_explicit_head_dim()
        if load_4bit:
            from transformers import BitsAndBytesConfig
            q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                   bnb_4bit_compute_dtype=torch.bfloat16)
            base = AutoModel.from_pretrained(pretrained_dir, dtype=torch.bfloat16, attn_implementation="sdpa",
                                             quantization_config=q, device_map={"": str(device)})
        elif load_weights:
            base = AutoModel.from_pretrained(pretrained_dir, dtype=torch.bfloat16, attn_implementation="sdpa")
        else:  # 추론 시: 구조만 만들고 가중치는 학습 체크포인트에서 읽는다
            base = AutoModel.from_config(AutoConfig.from_pretrained(pretrained_dir), dtype=torch.bfloat16,
                                         attn_implementation="sdpa")
        if grad_ckpt:
            base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            base.enable_input_require_grads()
        cfg = LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout, target_modules=LORA_TARGETS)
        self.backbone = get_peft_model(base, cfg)
        hidden = base.config.hidden_size
        self.dropout = nn.Dropout(head_dropout)
        self.head = nn.Linear(hidden, NUM_CLASSES)  # fp32
        nn.init.zeros_(self.head.weight)  # 시작 logit 0 (p=0.5). LM hidden 크기가 커서 기본 초기화는 초기 손실이 크다
        nn.init.zeros_(self.head.bias)

    def trainable_state_dict(self):
        """LoRA 가중치와 헤드만 저장한다. 사전학습 가중치는 pretrained_dir에서 다시 읽는다."""
        names = {n for n, p in self.named_parameters() if p.requires_grad}
        return {k: v for k, v in self.state_dict().items() if k in names}

    def forward(self, input_ids, attention_mask, end_pos):
        """input_ids [B, L] (오른쪽 padding), end_pos [B, T] (발화 끝 위치, padding은 0) -> logits [B, T, 9]."""
        h = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        idx = end_pos.unsqueeze(-1).expand(-1, -1, h.size(-1))
        g = torch.gather(h, 1, idx).float()
        return self.head(self.dropout(g))
