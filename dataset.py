import csv
import numpy as np
from torch.utils import data
from pathlib import Path
from tiktoken import Encoding
from tokenizer import create_tokenizer, train_bpe

def unwrap(path: Path) -> list[Path]:  # make a list of files

    if path.is_file():
        if path.suffix.lower() in {".txt", ".csv"}: return [path]
        return []

    return sorted(
        f for f in list(Path(path).rglob("*"))
        if f.is_file() and f.suffix.lower() in {".txt", ".csv"}
    )
    

def read_all(path: str | Path) -> str:
    path = Path(path)
    if path.suffix.lower() == ".txt":
        return path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8", newline="") as file:  # presume all .csv files are `id, text`
            return "\n".join(row["text"] for row in csv.DictReader(file))
    return ""

class Dataset(data.Dataset):
    """We are concerned about speed, not the memory, so this mf will store a .bin with the dataset"""

    def __init__(
        self,
        chunk_length: int,
    ) -> None:
        assert chunk_length > 0, "chunk_length must be positive"
        self.chunk_length = chunk_length

    @classmethod
    def from_files(
        cls,
        path: str | Path, 
        chunk_length: int,
        vocab_size: int | None = None,  # only needed if no tokenizer is provided
        tokenizer: Encoding | None = None,
        tokenizer_save_path: str | None = None
    ) -> "Dataset":
        
        path = Path(path)
        assert path.exists(), "dataset must exist"

        files = unwrap(path)

        if tokenizer is None:
            assert vocab_size is not None, "if no tokenizer is provided, vocab_size must be an integer"

            text = "\n".join(read_all(file) for file in files)
            ranks = train_bpe(text, vocab_size=vocab_size, path=tokenizer_save_path)
            tokenizer = create_tokenizer(ranks)

        dataset = cls(chunk_length)
        dataset.files = files
        dataset.tokenizer = tokenizer
        return dataset

    @classmethod
    def from_bin(
        cls,
        path: str | Path,
        dtype: str | np.dtype,
        chunk_length: int,
    ) -> "Dataset":
        dtype = np.dtype(dtype).newbyteorder("<")
        if dtype not in (np.dtype("<u2"), np.dtype("<u4"), np.dtype("<i8")):
            raise ValueError("dtype must be uint16, uint32, or int64")

        with Path(path).open("rb") as file:
            count = np.fromfile(file, dtype="<i8", count=1)
            assert count[0] >= 0, "invalid count"
            n_chunks = int(count[0])
            chunks = np.fromfile(file, dtype="<i8", count=2 * n_chunks)

        offset = 8 + n_chunks * 16
        token_bytes = Path(path).stat().st_size - offset
        
        dataset = cls(chunk_length)
        dataset.chunks = chunks.reshape(n_chunks, 2)
        dataset.tokens = (
            np.memmap(path, mode="r", dtype=dtype, offset=offset)
            if token_bytes else np.empty(0, dtype=dtype)
        )
        return dataset

