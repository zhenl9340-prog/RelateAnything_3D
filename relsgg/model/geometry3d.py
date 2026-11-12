"""Optional AABB geometry in IGGT's native frame; no gravity or metric assumptions."""
import torch
from torch import nn


def pair_geometry3d(subject, object, scale):
    """Two [...,2,3] boxes and a broadcastable scene scale -> [...,17]."""
    if subject.shape != object.shape or subject.shape[-2:] != (2, 3):
        raise ValueError('Expected equally shaped [...,2,3] AABBs')
    scale = torch.as_tensor(scale, device=subject.device, dtype=subject.dtype)
    if not torch.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError('Scene scale must be positive and finite')
    if not torch.isfinite(subject).all() or not torch.isfinite(object).all():
        raise ValueError('AABBs must be finite')
    if (subject[..., 1, :] < subject[..., 0, :]).any() or (object[..., 1, :] < object[..., 0, :]).any():
        raise ValueError('AABB maximum is below its minimum')
    while scale.ndim < subject.ndim:
        scale = scale.unsqueeze(-1)
    # Normalize before taking ratios so epsilon scales with the scene too.
    s, o = subject / scale, object / scale
    ss = (s[..., 1, :] - s[..., 0, :]).clamp(min=1e-6)
    so = (o[..., 1, :] - o[..., 0, :]).clamp(min=1e-6)
    delta = o.mean(-2) - s.mean(-2)
    vs, vo = ss.prod(-1, keepdim=True), so.prod(-1, keepdim=True)
    intersection_size = (torch.minimum(s[..., 1, :], o[..., 1, :]) -
                         torch.maximum(s[..., 0, :], o[..., 0, :])).clamp(min=0)
    intersection = intersection_size.prod(-1, keepdim=True)
    gap = (torch.maximum(s[..., 0, :], o[..., 0, :]) -
           torch.minimum(s[..., 1, :], o[..., 1, :])).clamp(min=0)
    ratios = (so / ss).log()
    return torch.cat([delta, delta / ss, ratios, ratios.sum(-1, keepdim=True),
                      delta.norm(dim=-1, keepdim=True), gap,
                      intersection / (vs + vo - intersection).clamp(min=1e-18),
                      intersection / vs, intersection / vo], dim=-1)


class Geometry3DAdapter(nn.Module):
    def __init__(self, d_model=512, eta=.01):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(17, 256), nn.GELU(),
                                     nn.Linear(256, d_model), nn.LayerNorm(d_model))
        self.eta = nn.Parameter(torch.tensor(float(eta)))

    def forward(self, geometry):
        return self.eta * self.encoder(geometry)
