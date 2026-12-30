"""A small causal decoder with one-token shift for key/value binding."""

import torch.nn as nn
import torch.nn.functional as F

from data import KEYS, VALUES


class RecallNet(nn.Module):
    def __init__(self, attention, width=128, heads=4):
        super().__init__()
        if width % heads:
            raise ValueError("width must be divisible by heads")
        self.heads = heads
        self.attention = attention
        self.embed = nn.Embedding(KEYS + VALUES, width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.ffn = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width),
                                 nn.GELU(), nn.Linear(2 * width, width))
        self.readout = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, VALUES))

    def forward(self, tokens):
        b, t = tokens.shape
        x = self.embed(tokens)
        q, k, v = self.qkv(x).reshape(b, t, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        # At position t, associate the key from t-1 with the current value.
        # This shift is identical for both methods and never reads future tokens.
        k = F.pad(k[:, :, :-1], (0, 0, 1, 0))
        y = self.attention(q, k, v).transpose(1, 2).reshape_as(x)
        x = x + self.out(y)
        return self.readout(x + self.ffn(x))
