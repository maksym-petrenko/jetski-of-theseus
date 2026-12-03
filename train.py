import argparse
import math
import os
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
import wandb
import yaml
from torch.utils.data import DataLoader, Subset

from dataset import Dataset
from models import LLM
from tokenizer import load_tokenizer


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("--name", default=None)
    args = parser.parse_args()

    config = SimpleNamespace(**yaml.safe_load(args.config.read_text()))
    torch.manual_seed(config.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    out_dir = Path(config.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer_path = out_dir / "tokenizer.tiktoken"
    chunk_length = config.model_kwargs["context_window"] + 1

    dataset = Dataset.from_files(
        config.data,
        chunk_length,
        vocab_size=config.bpe_vocab_size,
        tokenizer=load_tokenizer(str(tokenizer_path)) if tokenizer_path.exists() else None,
        tokenizer_save_path=str(tokenizer_path),
        output_path=out_dir / "dataset.bin",
        overlap=config.overlap,
    )

    stride = max(1, round(chunk_length * (1 - config.overlap)))
    split = int(len(dataset) * config.train_fraction)
    gap = math.ceil(chunk_length / stride) - 1
    train_data = DataLoader(Subset(dataset, range(split)), batch_size=config.batch_size, shuffle=True)
    val_data = DataLoader(Subset(dataset, range(split + gap, len(dataset))), batch_size=config.batch_size)

    config.model_kwargs |= {"vocab_size": dataset.tokenizer.n_vocab, "tokenizer_path": str(tokenizer_path)}
    model = LLM(**config.model_kwargs).to(device)

    hidden  = [p for n, p in model.named_parameters() if p.ndim == 2 and "embed" not in n]
    rest    = [p for n, p in model.named_parameters() if not (p.ndim == 2 and "embed" not in n)]
    muon    = torch.optim.Muon(hidden, lr=config.muon_lr, adjust_lr_fn="match_rms_adamw", **config.muon_kwargs)
    adam    = torch.optim.AdamW(rest, lr=config.adamw_lr, **config.adamw_kwargs)

    run = wandb.init(project="jetski-of-theseus", name=args.name, config=vars(config), dir=os.environ.get("WANDB_DIR"))
    print(f"wandb: {run.url}")

    try:
        step = 0
        for epoch in range(1, config.epochs + 1):

            train_loss, train_tokens = 0, 0
            for x in train_data:

                x = x.to(device)
                pred = model(x[:, :-1])

                loss = F.cross_entropy(pred.flatten(0, 1), x[:, 1:].flatten(), ignore_index=Dataset.PAD)

                loss.backward()

                muon.step()
                adam.step()
                muon.zero_grad()
                adam.zero_grad()

                step += 1
                n_tokens = (x[:, 1:] != Dataset.PAD).sum().item()
                train_loss += loss.item() * n_tokens
                train_tokens += n_tokens
                wandb.log({"train_loss_step": loss.item()}, step=step)

            val_loss, val_tokens = 0, 0
            with torch.no_grad():
                for x in val_data:

                    x = x.to(device)
                    y = x[:, 1:]
                    val_loss += F.cross_entropy(model(x[:, :-1]).flatten(0, 1), y.flatten(), ignore_index=Dataset.PAD, reduction="sum").item()
                    val_tokens += (y != Dataset.PAD).sum().item()

            wandb.log({"epoch": epoch, "train_loss": train_loss / train_tokens, "val_loss": val_loss / val_tokens}, step=step)

        torch.save({"model": model.state_dict(), "config": vars(config)}, out_dir / "model.pt")

    finally:
        wandb.finish()
