"""Mission 4 손실 함수 모음 (파일 11).

train.py의 --loss 옵션으로 고른다. 모두 (logits, y) -> 스칼라 손실이고, 샘플과 증상 전체의 평균이다.
  logits: (배치, 9) float32,  y: (배치, 9) 0/1 정답.

[asl] Asymmetric Loss (Ridnik et al., arXiv 2009.14119)
    양성(y=1): -(1 - p)^gamma_pos * log(p)
    음성(y=0): -(p_m)^gamma_neg * log(1 - p_m),   p_m = max(p - margin, 0)
    논문 멀티라벨 기본값: gamma_pos=0, gamma_neg=4, margin=0.05.
    논문 공식 코드는 합(sum)을 쓰지만 여기서는 BCE와 스케일을 맞추려고 평균을 쓴다(내 변경).

[cb] Class-Balanced Loss (Cui et al., arXiv 1901.05555) 의 시그모이드 버전
    클래스 i의 유효 샘플 수 E_i = (1 - beta^n_i) / (1 - beta), 가중치는 1/E_i.
    멀티라벨은 DB 논문 부록처럼 "정답인 증상들의 E 평균"으로 샘플 하나의 가중치를 만든다(부록 설명: beta=0.99/0.9 사용).
    1/E_i는 합이 증상 수(9)가 되도록 정규화한다(Cui 논문과 같은 정규화). gamma > 0이면 focal 항 (1-p_t)^gamma가 붙는다.
    ※ 우리 데이터는 증상별 샘플 수 차이가 2~3배라서 beta <= 0.999에서는 가중치가 거의 같다(효과가 작을 수 있다).

[db] Distribution-Balanced Loss (Wu et al., arXiv 2007.09654)
    1) 재균형 가중치: P^C_i = 1/(C n_i),  P^I(x) = (1/C) * sum_{j: y_j=1} 1/n_j,  r_i = P^C_i / P^I(x)
       평활화: r_hat = alpha + sigmoid(beta * (r - mu)). 정답과 오답 모두에 곱한다.
    2) NT-BCE (negative-tolerant regularization): 증상별 기준점 nu_i = -kappa * b_i, b_i = log(p_i / (1 - p_i)), p_i = n_i / N
       양성: softplus(-(z - nu)),  음성: (1/lambda) * softplus(lambda * (z - nu))
    논문 기본값(COCO-MLT): alpha=0.1, beta=10, mu=0.2, lambda=2, kappa=0.05 (VOC-MLT: mu=0.3, lambda=5).
    ※ 이 값들은 이미지 데이터용이라 우리 데이터에서 맞는지는 모른다. 논문의 분류기 bias 초기화는 구현하지 않았다.

counts: 증상별 학습 샘플 수 n_i (정답인 샘플 수), n_total: 학습 샘플 전체 수 N.
"""
import torch
import torch.nn.functional as F


class AsymmetricLoss(torch.nn.Module):
    def __init__(self, gamma_neg=4.0, gamma_pos=0.0, margin=0.05, eps=1e-8):
        super().__init__()
        self.gamma_neg, self.gamma_pos, self.margin, self.eps = gamma_neg, gamma_pos, margin, eps

    def forward(self, logits, y):
        p = torch.sigmoid(logits)
        p_m = (p - self.margin).clamp(min=0)                          # 음성의 확률을 margin만큼 낮춘다
        loss_pos = y * ((1 - p) ** self.gamma_pos) * torch.log(p.clamp(min=self.eps))
        loss_neg = (1 - y) * (p_m ** self.gamma_neg) * torch.log((1 - p_m).clamp(min=self.eps))
        return -(loss_pos + loss_neg).mean()


class ClassBalancedLoss(torch.nn.Module):
    def __init__(self, counts, beta=0.99, gamma=0.0):
        super().__init__()
        n = torch.as_tensor(counts, dtype=torch.float64)
        eff = (1.0 - beta ** n) / (1.0 - beta)                       # 유효 샘플 수 E_i
        w = 1.0 / eff
        w = w / w.sum() * len(n)                                     # 합이 증상 수가 되도록 정규화
        self.register_buffer("w", w.float())
        self.gamma = gamma

    def forward(self, logits, y):
        bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")   # (배치, 9)
        if self.gamma > 0:                                           # focal 항: 쉬운 칸의 손실을 줄인다
            p = torch.sigmoid(logits)
            p_t = p * y + (1 - p) * (1 - y)
            bce = bce * (1 - p_t) ** self.gamma
        npos = y.sum(1, keepdim=True)
        w_sample = torch.where(npos > 0, (y * self.w).sum(1, keepdim=True) / npos.clamp(min=1),
                               torch.ones_like(npos))                # 정답인 증상들의 가중치 평균
        return (w_sample * bce).mean()


class DistributionBalancedLoss(torch.nn.Module):
    def __init__(self, counts, n_total, alpha=0.1, beta=10.0, mu=0.2, lam=2.0, kappa=0.05):
        super().__init__()
        n = torch.as_tensor(counts, dtype=torch.float64).clamp(min=1)
        p = (n / float(n_total)).clamp(1e-6, 1 - 1e-6)
        b = torch.log(p / (1 - p))                                   # 클래스 사전확률의 로짓 (b_i)
        self.register_buffer("inv_n", (1.0 / n).float())
        self.register_buffer("nu", (-kappa * b).float())
        self.alpha, self.beta, self.mu, self.lam = alpha, beta, mu, lam

    def forward(self, logits, y):
        denom = (y * self.inv_n).sum(1, keepdim=True)                # sum_{j: y_j=1} 1/n_j
        r = torch.where(denom > 0, self.inv_n / denom.clamp(min=1e-12), torch.ones_like(logits))
        r_hat = self.alpha + torch.sigmoid(self.beta * (r - self.mu))   # 평활화된 재균형 가중치
        z = logits - self.nu                                         # 증상별 기준점 이동
        loss_pos = F.softplus(-z)
        loss_neg = F.softplus(self.lam * z) / self.lam
        return (r_hat * (y * loss_pos + (1 - y) * loss_neg)).mean()


def build_loss(name, counts, n_total, args, device):
    """train.py가 부르는 함수. args에서 하이퍼파라미터를 읽어 손실 객체를 만든다."""
    if name == "asl":
        loss = AsymmetricLoss(args.asl_gn, args.asl_gp, args.asl_m)
    elif name == "cb":
        loss = ClassBalancedLoss(counts, args.cb_beta, args.cb_gamma)
    elif name == "db":
        loss = DistributionBalancedLoss(counts, n_total, args.db_alpha, args.db_beta, args.db_mu,
                                        args.db_lambda, args.db_kappa)
    else:
        raise ValueError(name)
    return loss.to(device)
