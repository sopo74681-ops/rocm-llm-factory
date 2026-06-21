"""Data pipeline for LLM fine-tuning — loading, preprocessing, tokenization."""

import logging
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Union
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader

logger = logging.getLogger(__name__)


@dataclass
class DataConfig:
    dataset: str = "alpaca"
    dataset_path: Optional[str] = None
    max_length: int = 2048
    val_split: float = 0.05
    num_workers: int = 4
    format: str = "alpaca"  # alpaca | sharegpt | raw | jsonl


class TextDataset(Dataset):
    """Tokenized text dataset for causal LM training."""

    def __init__(self, encodings: List[Dict[str, torch.Tensor]]):
        self.encodings = encodings

    def __len__(self):
        return len(self.encodings)

    def __getitem__(self, idx):
        return self.encodings[idx]


def load_alpaca(path: Optional[str] = None) -> List[Dict]:
    """Load Alpaca-format dataset (instruction/input/output)."""
    import json

    if path and Path(path).exists():
        with open(path) as f:
            return json.load(f)

    # Default: try HuggingFace datasets
    try:
        from datasets import load_dataset
        ds = load_dataset("tatsu-lab/alpaca", split="train")
        return [dict(row) for row in ds]
    except Exception as e:
        logger.warning(f"could not load alpaca dataset: {e}")
        # Return synthetic data for testing
        return [
            {"instruction": "Explain gradient descent", "input": "", "output": "Gradient descent is an optimization algorithm that iteratively adjusts parameters in the direction of steepest decrease of the loss function."},
            {"instruction": "Write a Python function", "input": "to calculate fibonacci", "output": "def fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)"},
        ]


def load_sharegpt(path: Optional[str] = None) -> List[Dict]:
    """Load ShareGPT-format dataset (conversations list)."""
    import json

    if path and Path(path).exists():
        with open(path) as f:
            return json.load(f)
    return []


def load_jsonl(path: str) -> List[Dict]:
    """Load generic JSONL dataset."""
    import json
    data = []
    with open(path) as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data


def format_alpaca_prompt(sample: Dict) -> str:
    """Format an Alpaca sample into a training prompt."""
    instruction = sample.get("instruction", "")
    inp = sample.get("input", "")
    output = sample.get("output", "")

    if inp:
        return f"### Instruction:\n{instruction}\n\n### Input:\n{inp}\n\n### Response:\n{output}"
    return f"### Instruction:\n{instruction}\n\n### Response:\n{output}"


def format_sharegpt_prompt(sample: Dict) -> str:
    """Format a ShareGPT conversation."""
    conversations = sample.get("conversations", [])
    parts = []
    for turn in conversations:
        role = turn.get("from", turn.get("role", "user"))
        content = turn.get("value", turn.get("content", ""))
        if role in ("human", "user"):
            parts.append(f"### Human:\n{content}")
        elif role in ("gpt", "assistant"):
            parts.append(f"### Assistant:\n{content}")
    return "\n\n".join(parts)


def tokenize_dataset(
    raw_data: List[Dict],
    tokenizer: Any,
    max_length: int = 2048,
    format_fn=None,
) -> List[Dict[str, torch.Tensor]]:
    """Tokenize raw data into model-ready tensors."""
    if format_fn is None:
        format_fn = format_alpaca_prompt

    encodings = []
    skipped = 0

    for sample in raw_data:
        text = format_fn(sample)
        if not text.strip():
            skipped += 1
            continue

        tokenized = tokenizer(
            text,
            truncation=True,
            max_length=max_length,
            padding="max_length",
            return_tensors="pt",
        )

        input_ids = tokenized["input_ids"].squeeze(0)
        attention_mask = tokenized["attention_mask"].squeeze(0)

        # Labels are input_ids shifted (for causal LM)
        labels = input_ids.clone()
        labels[attention_mask == 0] = -100  # Ignore padding in loss

        encodings.append({
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        })

    if skipped > 0:
        logger.warning(f"skipped {skipped} empty samples")
    logger.info(f"tokenized {len(encodings)} samples (max_length={max_length})")
    return encodings


class DataPipeline:
    """End-to-end data pipeline for LLM fine-tuning."""

    def __init__(self, config: DataConfig, tokenizer: Any):
        self.config = config
        self.tokenizer = tokenizer

    def prepare(self) -> tuple:
        """Load, tokenize, and split dataset. Returns (train_dataset, val_dataset)."""
        logger.info(f"preparing dataset: {self.config.dataset}")

        # Load raw data
        if self.config.format == "alpaca":
            raw = load_alpaca(self.config.dataset_path)
            format_fn = format_alpaca_prompt
        elif self.config.format == "sharegpt":
            raw = load_sharegpt(self.config.dataset_path)
            format_fn = format_sharegpt_prompt
        elif self.config.format == "jsonl":
            raw = load_jsonl(self.config.dataset_path)
            format_fn = format_alpaca_prompt
        else:
            raise ValueError(f"unknown format: {self.config.format}")

        logger.info(f"loaded {len(raw)} raw samples")

        # Tokenize
        encodings = tokenize_dataset(
            raw, self.tokenizer, self.config.max_length, format_fn
        )

        # Split train/val
        n_val = max(1, int(len(encodings) * self.config.val_split))
        val_data = encodings[:n_val]
        train_data = encodings[n_val:]

        train_ds = TextDataset(train_data)
        val_ds = TextDataset(val_data)

        logger.info(f"train: {len(train_ds)}, val: {len(val_ds)}")
        return train_ds, val_ds

    def get_dataloaders(self, batch_size: int = 4) -> tuple:
        """Get train and val dataloaders."""
        train_ds, val_ds = self.prepare()

        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=self.config.num_workers,
            pin_memory=True,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=self.config.num_workers,
            pin_memory=True,
        )

        return train_loader, val_loader
