"""99D input -> 13D teacher imitation, with explicit causal trend evidence.

Separate checkpoint/version; never overwrites V2.2 encoder. The trend evidence
comes from the SAME 99D input. This does not establish incremental LLM value.
"""
import torch
from torch import nn
from semantic.student_v22 import SemanticStudent
from semantic.features_v22 import FEATURE_DIMS,FEATURE_VERSION
from semantic.prompting import VALID_TRENDS
from semantic.trend_features_v23 import trend_aux_batch

MODEL_VERSION = 'mec-trend-aware-student-v2.3-1'


class TrendAwareStudent(SemanticStudent):
    def __init__(self, hidden=(128,64)):
        super().__init__(hidden)
        self.trend_head = nn.Linear(hidden[-1] + 6, len(VALID_TRENDS))

    def forward(self,x):
        latent = self.backbone(x)
        # Causal evidence is non-trainable and does not contain teacher labels.
        evidence = trend_aux_batch(x.detach().cpu().numpy())
        evidence = torch.as_tensor(evidence, dtype=x.dtype, device=x.device)
        trend_input = torch.cat([latent,evidence], dim=-1)
        return (torch.sigmoid(self.score_head(latent)),
                self.trend_head(trend_input),
                self.bottleneck_head(latent))


def load_student_v23(path,device='cpu'):
    ckpt = torch.load(str(path), map_location=device, weights_only=True)
    if (ckpt.get('model_version') != MODEL_VERSION or
        ckpt.get('feature_version') != FEATURE_VERSION or
        ckpt.get('input_dim') != FEATURE_DIMS or
        ckpt.get('supervision_source') not in ('api_response', 'deterministic_rule')):
        raise ValueError('Incompatible or unproven v2.3 checkpoint')
    model=TrendAwareStudent(hidden=tuple(ckpt['hidden'])).to(device)
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    return model,ckpt
