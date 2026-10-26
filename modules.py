import torch
from torch import nn


def _rope_blocks(distances: torch.Tensor, d_head: int, base: int = 10000, dtype: torch.dtype = torch.float32, device: torch.device | str = "cpu") -> torch.Tensor:

    assert d_head % 2 == 0  # d_head must be even for rotations to works properly
    angles = torch.outer(distances, base ** (-2 * torch.arange(d_head // 2).to(dtype=torch.float64, device=device) / d_head))

    sin = torch.sin(angles).to(dtype=dtype)
    cos = torch.cos(angles).to(dtype=dtype)

    return torch.stack([torch.stack([cos, -sin], -1), torch.stack([sin, cos], -1)], -2)
    


def RoPE(x: torch.Tensor, base: int = 10000) -> torch.Tensor:
    """Just classical RoPE
    x: (..., T, d_head)
    """
    
    blocks = _rope_blocks(torch.arange(x.shape[-2]).to(device=x.device), x.shape[-1], base=base, dtype=x.dtype, device=x.device)
   
    return torch.einsum("tfij,...tfj->...tfi", blocks, x.unflatten(-1, (x.shape[-1] // 2, 2))).flatten(-2)
