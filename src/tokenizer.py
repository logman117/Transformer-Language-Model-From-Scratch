"""
Character-Level Tokenizer
Simple tokenizer that operates on individual characters.
"""
import json
from typing import List, Optional


class CharacterTokenizer:
    """Character-level tokenizer for text data."""

    def __init__(self):
        """Initialize tokenizer with special tokens."""
        self.pad_token = "<PAD>"
        self.unk_token = "<UNK>"
        self.char_to_idx = {}
        self.idx_to_char = {}
        self.vocab_size = 0
        self._fitted = False

    def fit(self, text: str) -> 'CharacterTokenizer':
        """
        Build vocabulary from text.

        Args:
            text: Input text to build vocabulary from

        Returns:
            self for method chaining
        """
        # Get unique characters
        chars = sorted(set(text))

        # Build vocabulary with special tokens first
        self.char_to_idx = {
            self.pad_token: 0,
            self.unk_token: 1
        }

        # Add characters
        for i, char in enumerate(chars):
            self.char_to_idx[char] = i + 2

        # Build reverse mapping
        self.idx_to_char = {idx: char for char, idx in self.char_to_idx.items()}

        self.vocab_size = len(self.char_to_idx)
        self._fitted = True

        return self

    def encode(self, text: str) -> List[int]:
        """
        Encode text to list of token indices.

        Args:
            text: Input text to encode

        Returns:
            List of integer token indices
        """
        if not self._fitted:
            raise ValueError("Tokenizer must be fitted before encoding")

        unk_idx = self.char_to_idx[self.unk_token]
        return [self.char_to_idx.get(char, unk_idx) for char in text]

    def decode(self, tokens: List[int]) -> str:
        """
        Decode token indices back to text.

        Args:
            tokens: List of token indices

        Returns:
            Decoded text string
        """
        if not self._fitted:
            raise ValueError("Tokenizer must be fitted before decoding")

        chars = []
        for idx in tokens:
            char = self.idx_to_char.get(idx, self.unk_token)
            # Skip special tokens in output
            if char not in (self.pad_token, self.unk_token):
                chars.append(char)
            elif char == self.unk_token:
                chars.append('?')  # Replace unknown with ?

        return ''.join(chars)

    def encode_batch(self, texts: List[str]) -> List[List[int]]:
        """
        Encode multiple texts.

        Args:
            texts: List of input texts

        Returns:
            List of encoded token sequences
        """
        return [self.encode(text) for text in texts]

    def decode_batch(self, token_batch: List[List[int]]) -> List[str]:
        """
        Decode multiple token sequences.

        Args:
            token_batch: List of token sequences

        Returns:
            List of decoded texts
        """
        return [self.decode(tokens) for tokens in token_batch]

    def pad(self, tokens: List[int], max_length: int) -> List[int]:
        """
        Pad or truncate sequence to max_length.

        Args:
            tokens: Input token sequence
            max_length: Target length

        Returns:
            Padded/truncated token sequence
        """
        pad_idx = self.char_to_idx[self.pad_token]

        if len(tokens) >= max_length:
            # Truncate
            return tokens[:max_length]
        else:
            # Pad
            return tokens + [pad_idx] * (max_length - len(tokens))

    def save(self, path: str) -> None:
        """
        Save tokenizer to JSON file.

        Args:
            path: File path to save to
        """
        data = {
            'pad_token': self.pad_token,
            'unk_token': self.unk_token,
            'char_to_idx': self.char_to_idx,
            'vocab_size': self.vocab_size
        }

        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str) -> 'CharacterTokenizer':
        """
        Load tokenizer from JSON file.

        Args:
            path: File path to load from

        Returns:
            Loaded CharacterTokenizer instance
        """
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        tokenizer = cls()
        tokenizer.pad_token = data['pad_token']
        tokenizer.unk_token = data['unk_token']
        tokenizer.char_to_idx = data['char_to_idx']
        tokenizer.vocab_size = data['vocab_size']
        tokenizer.idx_to_char = {int(idx): char for char, idx in tokenizer.char_to_idx.items()}
        tokenizer._fitted = True

        return tokenizer
