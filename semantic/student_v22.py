"""Small semantic encoder trained against *real* cloud-LLM supervision.

It predicts three calibrated scores and probability distributions over four
load-trend categories and six bottleneck categories: 3+4+6=13 features.
"""
import numpy as np
import torch
from torch import nn
from semantic.features_v22 import FEATURE_DIMS,FEATURE_VERSION
from semantic.prompting import VALID_TRENDS, VALID_BOTTLENECKS

SEMANTIC_DIMS = 3 + len(VALID_TRENDS) + len(VALID_BOTTLENECKS)


class SemanticStudent(nn.Module):
    def __init__(self, hidden=(128,64)):
        super().__init__()
        widths=(FEATURE_DIMS,*hidden)
        layers=[]
        for a,b in zip(widths[:-1],widths[1:]):
            layers.extend([nn.Linear(a,b),nn.ReLU()])
        self.backbone=nn.Sequential(*layers)
        self.score_head=nn.Linear(widths[-1],3)
        self.trend_head=nn.Linear(widths[-1],len(VALID_TRENDS))
        self.bottleneck_head=nn.Linear(widths[-1],len(VALID_BOTTLENECKS))
        self.hidden=tuple(hidden)

    def forward(self, x):
        latent=self.backbone(x)
        return (torch.sigmoid(self.score_head(latent)),
                self.trend_head(latent), self.bottleneck_head(latent))

    def encode(self, x):
        scores,trend,bottleneck=self.forward(x)
        return torch.cat([scores,torch.softmax(trend,dim=-1),
                          torch.softmax(bottleneck,dim=-1)],dim=-1)


def load_student(path, device='cpu'):
    # checkpoint only stores numeric arrays and simple Python metadata.
    checkpoint=torch.load(str(path),map_location=device,weights_only=True)
    if checkpoint.get('feature_version')!=FEATURE_VERSION or checkpoint.get('input_dim')!=FEATURE_DIMS:
        raise ValueError('incompatible semantic input feature specification')
    if checkpoint.get('supervision_source')!='api_response':
        raise ValueError('checkpoint has no verified API supervision provenance')
    model=SemanticStudent(hidden=tuple(checkpoint['hidden'])).to(device)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    return model,checkpoint


@torch.no_grad()
def predict_semantics(student, feature_row):
    value=np.asarray(feature_row,dtype=np.float32).reshape(1,-1)
    if value.shape != (1,FEATURE_DIMS,) or not np.isfinite(value).all():
        raise ValueError(f'expected valid {FEATURE_DIMS}-dimensional input')
    tensor=torch.as_tensor(value,device=next(student.parameters()).device)
    output=student.encode(tensor).cpu().numpy().reshape(-1)
    if len(output)!=SEMANTIC_DIMS or not np.isfinite(output).all():
        raise RuntimeError('semantic encoder prediction invalid')
    return output.astype(np.float32)
