"""
Data Utilities for Language Model Training
Dataset classes and data loading for character-level language modeling.
"""
import os
import urllib.request
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Tuple, Optional

from .tokenizer import CharacterTokenizer


class TextDataset(Dataset):
    """Dataset for character-level language modeling."""

    def __init__(
        self,
        text: str,
        tokenizer: CharacterTokenizer,
        block_size: int = 256
    ):
        """
        Initialize dataset.

        Args:
            text: Input text data
            tokenizer: Fitted tokenizer
            block_size: Sequence length for training
        """
        self.block_size = block_size
        self.tokenizer = tokenizer

        # Encode full text
        self.data = torch.tensor(tokenizer.encode(text), dtype=torch.long)

    def __len__(self) -> int:
        return max(0, len(self.data) - self.block_size)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get a sequence and its target (shifted by 1)."""
        x = self.data[idx:idx + self.block_size]
        y = self.data[idx + 1:idx + self.block_size + 1]
        return x, y


def download_shakespeare(data_dir: str = "data") -> str:
    """
    Download Shakespeare dataset.

    Args:
        data_dir: Directory to save data

    Returns:
        Path to downloaded file
    """
    os.makedirs(data_dir, exist_ok=True)
    filepath = os.path.join(data_dir, "shakespeare.txt")

    if not os.path.exists(filepath):
        url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
        print(f"Downloading Shakespeare dataset from {url}...")
        urllib.request.urlretrieve(url, filepath)
        print(f"Downloaded to {filepath}")

    return filepath


def load_shakespeare(
    data_dir: str = "data",
    train_split: float = 0.9
) -> Tuple[str, str]:
    """
    Load Shakespeare dataset and split into train/val.

    Args:
        data_dir: Directory containing data
        train_split: Fraction of data for training

    Returns:
        Tuple of (train_text, val_text)
    """
    filepath = download_shakespeare(data_dir)

    with open(filepath, 'r', encoding='utf-8') as f:
        text = f.read()

    # Split data
    split_idx = int(len(text) * train_split)
    train_text = text[:split_idx]
    val_text = text[split_idx:]

    return train_text, val_text


def create_dataloaders(
    train_text: str,
    val_text: str,
    tokenizer: CharacterTokenizer,
    block_size: int = 256,
    batch_size: int = 64,
    num_workers: int = 0
) -> Tuple[DataLoader, DataLoader]:
    """
    Create train and validation dataloaders.

    Args:
        train_text: Training text
        val_text: Validation text
        tokenizer: Fitted tokenizer
        block_size: Sequence length
        batch_size: Batch size
        num_workers: Number of data loading workers

    Returns:
        Tuple of (train_loader, val_loader)
    """
    train_dataset = TextDataset(train_text, tokenizer, block_size)
    val_dataset = TextDataset(val_text, tokenizer, block_size)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, val_loader
