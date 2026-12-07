"""Builds the 5-dataset class-incremental text benchmark as an Avalanche scenario."""
import torch
from datasets import load_dataset
from torch.utils.data import TensorDataset
from transformers import AutoTokenizer
from avalanche.benchmarks.scenarios import benchmark_from_datasets
from avalanche.benchmarks.utils import _make_taskaware_classification_dataset as wrap

from config import TASKS, ORDERS


def load_task(name, tok, n_train, n_test, max_len, seed):
    """Returns {split: (x, y)}; x is [N, 2, L] = stacked (input_ids, attention_mask)."""
    cfg = TASKS[name]
    raw = load_dataset(cfg["path"])

    def encode(b):
        texts = [" ".join(s or "" for s in parts) for parts in zip(*[b[f] for f in cfg["fields"]])]
        e = tok(texts, truncation=True, padding="max_length", max_length=max_len)
        return {"ids": e["input_ids"], "mask": e["attention_mask"],
                "y": [l + cfg["offset"] for l in b[cfg["label"]]]}

    out = {}
    for split, n in (("train", n_train), ("test", n_test)):
        ds = raw[split].shuffle(seed=seed)
        ds = ds.select(range(min(n, len(ds))))
        ds = ds.map(encode, batched=True, remove_columns=ds.column_names, desc=f"{name}/{split}")
        ds.set_format("torch")
        ids = ds[:]["ids"]
        mask = ds[:]["mask"]
        labels = ds[:]["y"]

        out[split] = (
            torch.stack([ids, mask], dim=1),
            labels
        )
    return out


def build_benchmark(cfg):
    tok = AutoTokenizer.from_pretrained(cfg.model_name)
    streams = {"train": [], "test": []}
    for name in ORDERS[cfg.order]:
        data = load_task(name, tok, cfg.n_train, cfg.n_test, cfg.max_len, cfg.seed)
        for split, (x, y) in data.items():
            # task_labels=0 everywhere: single head, no task identity (class-incremental).
            streams[split].append(wrap(TensorDataset(x, y), task_labels=0, targets=y.tolist()))
    return benchmark_from_datasets(**streams)
