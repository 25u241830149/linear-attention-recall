"""Causal attention implementations. All inputs have shape [batch, heads, time, dim]."""

import torch
import torch.nn.functional as F


def elu_feature(x):
    return F.elu(x) + 1


def softmax_attention(q, k, v):
    return F.scaled_dot_product_attention(q, k, v, is_causal=True)


def linear_reference(q, k, v, feature=elu_feature):
    """Explicit quadratic oracle for small sequences and gradient tests."""
    weights = (feature(q) @ feature(k).transpose(-1, -2)).tril()
    return (weights @ v) / weights.sum(-1, keepdim=True).clamp_min(1e-6)


def linear_step(q, k, v, state=None, feature=elu_feature):
    """Process one token [B,H,D]. The state contains S [B,H,D,Dv] and z [B,H,D]."""
    q, k = feature(q), feature(k)
    update = k.unsqueeze(-1) * v.unsqueeze(-2)
    if state is None:
        s, z = update, k
    else:
        s, z = state[0] + update, state[1] + k
    numerator = (q.unsqueeze(-2) @ s).squeeze(-2)
    return numerator / (q * z).sum(-1, keepdim=True).clamp_min(1e-6), (s, z)


def linear_scan(q, k, v, feature=elu_feature):
    """Vectorize the recurrent equations for short training examples."""
    q, k = feature(q), feature(k)
    s = (k.unsqueeze(-1) * v.unsqueeze(-2)).cumsum(dim=2)
    z = k.cumsum(dim=2)
    numerator = (q.unsqueeze(-2) @ s).squeeze(-2)
    return numerator / (q * z).sum(-1, keepdim=True).clamp_min(1e-6)
