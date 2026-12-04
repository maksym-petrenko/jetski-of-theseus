import argparse
import codecs

import torch
from torch import Tensor

from models import LLM

def sample(logits: Tensor, temperature: float = 0.0) -> int:
    if temperature == 0:
        return logits.argmax().item()
    return torch.multinomial(torch.softmax(logits / temperature, dim=-1), 1).item()

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    parser.add_argument("--prompt", default="")
    parser.add_argument("--temperature", type=float, default=0.8)
    args = parser.parse_args()
    path, prompt, temperature = args.path, args.prompt, args.temperature

    utf8 = codecs.getincrementaldecoder("utf-8")()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    model = LLM.from_checkpoint(path, device=device)
    EOS = model.tokenizer.encode_single_token("<|EOS|>")

    logits = model.prefill(prompt)

    while True: 

        token = sample(logits, temperature)
        if token == EOS: break 
        print(utf8.decode(model.tokenizer.decode_single_token_bytes(token)), end="", flush=True)

        if model.next_token_pos >= model.context_window: break 
        
        logits = model.decode(token)
