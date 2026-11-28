import csv
import warnings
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
    return ""

class Dataset(data.Dataset):
    """We are concerned about speed, not the memory, so this mf will store a .bin with the dataset

    Assumes special token ids BOS=0, EOS=1, PAD=2.
    """

    BOS, EOS, PAD = 0, 1, 2

    def __init__(
        self,
        chunk_length: int,
        chunk_intervals: np.ndarray,
        data: str | Path,
        dtype: np.dtype,
        offset: int,  # itemsize + n_chunks + intervals in bytes
    ) -> None:
        self.chunk_length = chunk_length
        self.chunk_intervals = chunk_intervals
        self.data = data
        self.dtype = dtype
        self.offset = offset
        self.tokens = self._load_tokens()

    def _load_tokens(self) -> np.ndarray:
        return np.memmap(
            self.data,
            mode="r",
            dtype=self.dtype,
            offset=self.offset,
        ) if Path(self.data).stat().st_size > self.offset else np.empty(0, dtype=self.dtype)

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        del state["tokens"]
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self.tokens = self._load_tokens()

    @classmethod
    def from_files(
        cls,
        path: str | Path, 
        chunk_length: int,
        vocab_size: int | None = None,  # only needed if no tokenizer is provided
        tokenizer: Encoding | None = None,
        tokenizer_save_path: str | None = None,
        output_path: str | Path = "dataset.bin",
        overlap: float = 0.5,
    ) -> "Dataset":
        
        path = Path(path)
        assert path.exists(), "dataset must exist"

        files = unwrap(path)
        documents = []
        for file in files:
            if file.suffix.lower() == ".csv":
                with file.open(encoding="utf-8", newline="") as stream:  # presume all .csv files are `id, text`
                    documents.extend(row["text"] for row in csv.DictReader(stream))
            else:
                documents.append(read_all(file))
        
        assert documents, "the provided dataset is empty"

        if tokenizer is None:
            assert vocab_size is not None, "if no tokenizer is provided, vocab_size must be an integer"

            text = "\n".join(documents)
            ranks = train_bpe(text, vocab_size=vocab_size, path=tokenizer_save_path)
            tokenizer = create_tokenizer(ranks)

        dtype = np.dtype("<u2" if tokenizer.max_token_value <= 65535 else "<u4")

        specials = tokenizer.special_tokens_set
        kept = [document for document in documents if not any(token in document for token in specials)]
        if len(kept) < len(documents):
            warnings.warn(f"skipped {len(documents) - len(kept)} documents containing special tokens")

        stride = max(1, round(chunk_length * (1 - overlap)))
        tokens, intervals, offset = [], [], 0

        for i in range(0, len(kept), 1024):
            for encoded in tokenizer.encode_ordinary_batch(kept[i:i + 1024]):
                if not encoded:
                    continue
                document = np.array([cls.BOS, *encoded, cls.EOS], dtype=dtype)
                tokens.append(document)
                start, end = offset, offset + len(document)
                while True:
                    stop = min(start + chunk_length, end)
                    intervals.append((start, stop))
                    if stop == end:
                        break
                    start += stride
                offset = end

        with Path(output_path).open("wb") as file:
            np.array([dtype.itemsize, len(intervals)], dtype="<i8").tofile(file)
            np.asarray(intervals, dtype="<i8").tofile(file)
            np.concatenate(tokens).tofile(file)

        dataset = cls.from_bin(output_path, chunk_length)
        dataset.tokenizer = tokenizer
        return dataset

    @classmethod
    def from_bin(
        cls,
        path: str | Path,
        chunk_length: int,
    ) -> "Dataset":
        with Path(path).open("rb") as file:
            itemsize, n_chunks = np.fromfile(file, dtype="<i8", count=2).tolist()
            assert itemsize in (2, 4), "not a dataset .bin"
            assert n_chunks >= 0, "invalid count"
            chunks = np.fromfile(file, dtype="<i8", count=2 * n_chunks)
        
        return cls(
            chunk_length=chunk_length,
            chunk_intervals=chunks.reshape(n_chunks, 2),
            data=path,
            dtype=np.dtype(f"<u{itemsize}"),
            offset=16 + n_chunks * 16,
        )

    def __len__(self):
        return len(self.chunk_intervals)

    def __getitem__(self, index: int) -> np.ndarray:
        start, end = self.chunk_intervals[index]
        sample = np.full(self.chunk_length, self.PAD, dtype=np.int64)
        sample[:end - start] = self.tokens[start:end]
        return sample
