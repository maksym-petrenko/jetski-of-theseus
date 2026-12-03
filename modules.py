import torch
from torch import nn, Tensor


def _rope_blocks(distances: Tensor, d_head: int, base: int = 10000, dtype: torch.dtype = torch.float32, device: torch.device | str = "cpu") -> Tensor:

    assert d_head % 2 == 0  # d_head must be even for rotations to works properly
    angles = torch.outer(distances, base ** (-2 * torch.arange(d_head // 2).to(dtype=torch.float64, device=device) / d_head))

    sin = torch.sin(angles).to(dtype=dtype)
    cos = torch.cos(angles).to(dtype=dtype)

    return torch.stack([torch.stack([cos, -sin], -1), torch.stack([sin, cos], -1)], -2)    


def RoPE(x: Tensor, base: int = 10000, start: int=0) -> Tensor:
    """Just classical RoPE
    x: (..., T, d_head)
    """
    
    blocks = _rope_blocks(torch.arange(start, start + x.shape[-2]).to(device=x.device), x.shape[-1], base=base, dtype=x.dtype, device=x.device)
   
    return torch.einsum("tfij,...tfj->...tfi", blocks, x.unflatten(-1, (x.shape[-1] // 2, 2))).flatten(-2)


class CausalMHA(nn.Module):

    def __init__(self, d_model: int, d_head: int, n_heads: int, context_window: int) -> None:
       
        super().__init__()

        self.d_model = d_model
        self.d_head = d_head
        self.n_heads = n_heads
        self.context_window = context_window

        self.K = nn.Parameter(torch.normal(0, d_model ** -0.5, size=(d_model, n_heads * d_head)))
        self.Q = nn.Parameter(torch.normal(0, d_model ** -0.5, size=(d_model, n_heads * d_head)))
        self.V = nn.Parameter(torch.normal(0, d_model ** -0.5, size=(d_model, n_heads * d_head)))
        self.O = nn.Parameter(torch.normal(0, d_head  ** -0.5, size=(n_heads * d_head, d_model)))

    def forward(
        self,
        x: Tensor,
        mask: Tensor | None = None,
        cache: list[Tensor | None] | None = None,
        layer: int = 0,
        pos: int = 0,
    ) -> Tensor:

        K = torch.einsum("...td,dhn->...htn", x, self.K.view(self.d_model, self.n_heads, self.d_head))
        K = RoPE(K, start=pos)
        Q = torch.einsum("...td,dhn->...htn", x, self.Q.view(self.d_model, self.n_heads, self.d_head))
        Q = RoPE(Q, start=pos)
        V = torch.einsum("...td,dhn->...htn", x, self.V.view(self.d_model, self.n_heads, self.d_head))

        if cache is not None:  # will update the cache in place
            T = K.shape[-2]
            if cache[layer] is None:
                cache[layer] = K.new_empty((2, *K.shape[:-2], self.context_window, self.d_head))
            cache[layer][0, ..., pos:pos + T, :] = K
            cache[layer][1, ..., pos:pos + T, :] = V
            K = cache[layer][0, ..., :pos + T, :]
            V = cache[layer][1, ..., :pos + T, :]

        x = torch.einsum("...htn,...hsn->...hts", Q, K)
        x = x * (self.d_head ** -0.5)
        if mask is None:
            mask = torch.tril(torch.ones(x.shape[-2:], device=x.device, dtype=torch.bool), diagonal=x.shape[-1] - x.shape[-2])
        x = x.masked_fill(~mask, float("-inf"))
        x = torch.softmax(x, dim=-1)
        
        x = torch.einsum("...hts,...hsn->...htn", x, V)
        x = torch.einsum("...htn,hnd->...td", x, self.O.view(self.n_heads, self.d_head, self.d_model))

        return x


class RMSNorm(nn.Module):

    def __init__(self, dim: int, epsilon: float = 1e-6) -> None:
        
        super().__init__()

        self.epsilon = epsilon
        self.weight = nn.Parameter(torch.ones(dim))


    def forward(self, x: Tensor) -> Tensor:
        original_dtype = x.dtype
        if original_dtype in (torch.float16, torch.bfloat16):
            x = x.float()

        x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.epsilon)
        x = (x * self.weight).to(original_dtype)
        return x       


class FFN(nn.Module):

    def __init__(self, d_model: int, inner_dim: int | None = None) -> None:

        super().__init__()

        if inner_dim is None:
            inner_dim = d_model * 4
        
        self.A = nn.Parameter(torch.normal(0, d_model   ** -0.5, size=(inner_dim, d_model)))
        self.B = nn.Parameter(torch.normal(0, inner_dim ** -0.5, size=(d_model, inner_dim)))


    def forward(self, x: Tensor) -> Tensor:

        return nn.functional.relu(x @ self.A.T).pow(2) @ self.B.T


class AttentionBlock(nn.Module):

    def __init__(self, d_model: int, d_head: int, n_heads: int, context_window: int, ffn_inner_dim: int | None = None) -> None:
        
        super().__init__()

        self.MHA = CausalMHA(d_model, d_head, n_heads, context_window)
        self.N1  = RMSNorm(d_model)
        self.FFN = FFN(d_model, ffn_inner_dim)
        self.N2  = RMSNorm(d_model)

    def forward(self, x: Tensor, cache: list[Tensor | None] | None = None, layer: int = 0, pos: int = 0) -> Tensor:

        x = x + self.MHA(self.N1(x), cache=cache, layer=layer, pos=pos)
        x = x + self.FFN(self.N2(x))

        return x
