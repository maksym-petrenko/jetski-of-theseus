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
        tokenizer_path: str,
        ffn_inner_dim: int | None = None,  # default to d_model * 4
        pad_idx: int | None = 2
    ) -> None:

        super().__init__()
   
        assert d_head % 2 == 0, "RoPE only handles even head dim"

        self.tokenizer = load_tokenizer(tokenizer_path)
        assert vocab_size == self.tokenizer.n_vocab, "model's vocab_size doesn't match tokenizer's"  # this to make sure the intended vocab_size is used in the model

        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.decode = nn.Linear(d_model, vocab_size, bias=False)

        self.blocks = nn.ModuleList([AttentionBlock(d_model, d_head, n_heads, ffn_inner_dim) for _ in range(n_blocks)])
        self.norm = RMSNorm(d_model)

        self.BOS = self.tokenizer.encode_single_token("<|BOS|>")

    def prefill(self, x: Tensor) -> tuple[Tensor, Tensor]:

        ...

    def decode(self, x: Tensor, cache: Tensor) -> tuple[Tensor, Tensor]:

        ...

    def forward(self, x: str, temperature: float = 0.0) -> str | Tensor:
    
        x = torch.tensor([self.BOS] + self.tokenizer.encode_ordinary(x), device=self.embed.weight.device)
        x = self.embed(x)
        
        for block in self.blocks:
            x = block(x)  # not nn.Sequential so that I have more control in the future

        x = self.norm(x)
        x = self.decode(x)
    
        if raw_logits:
            return x

        x = x[-1]  # only the last token 

        if temperature == 0.0:
            id = x.argmax().item()
        else:
            x = torch.softmax(x / temperature, dim=-1)
            id = torch.multinomial(x, num_samples=1)

        tokens = self.tokenizer.decode([id])  # s for batch

        return tokens
