"""A synthetic multi-query recall task. No downloads or pretrained weights."""

import torch

KEYS = 64
VALUES = 32


def sample(batch, pairs, generator, device):
    """Return integer tokens [B,3N] and targets [B,N] in query order."""
    if not 1 <= pairs <= KEYS:
        raise ValueError(f"pairs must be between 1 and {KEYS}")
    # The CPU generator gives paired inputs across devices and model variants.
    keys = torch.rand(batch, KEYS, generator=generator).argsort(1)[:, :pairs]
    values = torch.randint(VALUES, (batch, pairs), generator=generator)
    order = torch.rand(batch, pairs, generator=generator).argsort(1)
    records = torch.stack([keys, values + KEYS], dim=2).flatten(1)
    tokens = torch.cat([records, keys.gather(1, order)], dim=1)
    return tokens.to(device), values.gather(1, order).to(device)
