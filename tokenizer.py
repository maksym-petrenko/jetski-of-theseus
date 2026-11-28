"""Provides helper funcions, but can also be run independently to train and save BPE."""

from pathlib import Path

import argparse
import tiktoken
from tiktoken._educational import bpe_train
from tiktoken.load import dump_tiktoken_bpe, load_tiktoken_bpe

PATTERN = (
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?[\p{L}]+"""
    r"""| ?[\p{N}]+| ?[^\s\p{L}\p{N}]+"""
    r"""|\s+(?!\S)|\s+"""
)   # gotta be blunt, I just copied this one


def train_bpe(
    text: str,
    vocab_size: int = 10_000,
    path: str | None = None  # doesn't save if None
    ) -> dict[bytes, int]:

    ranks = bpe_train(
        data=text,
        vocab_size=vocab_size,
        pat_str=PATTERN,
        visualise=None,
    )

    if path is not None:
        if not path.endswith(".tiktoken"):
            path = f"{path}/tokenizer.tiktoken"
        
        dump_tiktoken_bpe(ranks, path)

    return ranks

def create_tokenizer(ranks: dict[bytes, int]) -> tiktoken.Encoding:

    return tiktoken.Encoding(
        name="who_cares",
        pat_str=PATTERN,
        mergeable_ranks={token: rank + 3 for token, rank in ranks.items()},
        special_tokens={
            "<|BOS|>": 0,
            "<|EOS|>": 1,
            "<|PAD|>": 2,
        }
    )

def load_tokenizer(path: str) -> tiktoken.Encoding:

    ranks = load_tiktoken_bpe(path)
    return create_tokenizer(ranks)

if __name__ == "__main__":


    parser = argparse.ArgumentParser()
    parser.add_argument("text_path", type=Path)
    parser.add_argument(
        "--vocab-size", "-v", type=int, default=10_000,
        help="Number of mergeable tokens, default=10000"
    )
    parser.add_argument(
        "--output-path", "-o", default="tokenizer.tiktoken"
    )
    args = parser.parse_args()

    text = args.text_path.read_text(encoding="utf-8")
    ranks = train_bpe(text, vocab_size=args.vocab_size, path=args.output_path)  # already saves

