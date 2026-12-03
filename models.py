import torch
from torch import nn, Tensor
from tokenizer import load_tokenizer
from modules import RMSNorm, AttentionBlock


class LLM(nn.Module):

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        d_head: int,  # must be divisible by 2
        n_heads: int,
        n_blocks: int,
        context_window: int,
        tokenizer_path: str,
        ffn_inner_dim: int | None = None,  # default to d_model * 4
        pad_idx: int | None = 2
    ) -> None:

        super().__init__()
   
        assert d_head % 2 == 0, "RoPE only handles even head dim"

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.d_head = d_head
        self.n_heads = n_heads
        self.n_blocks = n_blocks
        self.context_window = context_window
        self.tokenizer_path = tokenizer_path
        self.ffn_inner_dim = ffn_inner_dim
        self.pad_idx = pad_idx

        self.tokenizer = load_tokenizer(tokenizer_path)
        assert vocab_size == self.tokenizer.n_vocab, "model's vocab_size doesn't match tokenizer's"  # this to make sure the intended vocab_size is used in the model

        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.unembed = nn.Linear(d_model, vocab_size, bias=False)

        self.blocks = nn.ModuleList([AttentionBlock(d_model, d_head, n_heads, context_window, ffn_inner_dim) for _ in range(n_blocks)])
        self.norm = RMSNorm(d_model)

        self.BOS = self.tokenizer.encode_single_token("<|BOS|>")
        self.KV = [None] * self.n_blocks 
        self.next_token_pos = 0

    @classmethod
    def from_checkpoint(cls, path, device="cpu"):
        ckpt = torch.load(path, map_location=device)
        model = cls(**ckpt["config"]["model_kwargs"])
        model.load_state_dict(ckpt["model"])
        return model.to(device)
    
    @torch.inference_mode()
    def prefill(self, x: str | list[int] | Tensor) -> Tensor:
        if isinstance(x, str):
            x = [self.BOS] + self.tokenizer.encode_ordinary(x)

        assert len(x) <= self.context_window, "input exceeds context_window size"

        self.KV = [None] * self.n_blocks
        logits = self(x, cache=self.KV)

        self.next_token_pos = len(x)

        return logits[-1]

    @torch.inference_mode()
    def decode(self, token: int) -> Tensor:  # token should be sampled in the outer loop
        
        assert self.next_token_pos < self.context_window, "context_window overflow"

        logits = self([token], cache=self.KV, pos=self.next_token_pos)
        self.next_token_pos += 1

        return logits[-1]

    def forward(self, tokens: list[int] | Tensor, cache: list[Tensor | None] | None = None, pos: int = 0) -> Tensor:
        
        tokens = torch.as_tensor(tokens, device=self.embed.weight.device)

        x = self.embed(tokens)
        for i, block in enumerate(self.blocks):
            x = block(x, cache=cache, layer=i, pos=pos)
        
        return self.unembed(self.norm(x))
