This is a project that I intend to gradually improve for months if not years. 

No AI code will be in this repo (maybe apart from helpers for evals, plots and so on, but core code will only be human slop, not AI slop).

Here I build a small LLM that will be the most overengineered and overtested model ever.

How to use:

Set up environment:

```
conda env create -f environment.yml && conda activate jetski
```

Train the model:

```
python train.py configs/tinyshakespeare.yaml
```

or whatever config you come up with

Run:

```
python inference.py out/tinyshakespeare/model.pt --prompt "" --temperature 0.8
```

prompt stands for the first tokens (after BOS) after which the model generates. Use something like `"ROMEO:"`. Defaults to `""`.
