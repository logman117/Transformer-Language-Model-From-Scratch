"""
TDD Tests for Character-Level Tokenizer
Tests written FIRST following TDD methodology
"""
import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.tokenizer import CharacterTokenizer


class TestCharacterTokenizerCreation:
    """Tests for tokenizer initialization."""

    def test_tokenizer_creation(self):
        """Test that tokenizer can be created."""
        tokenizer = CharacterTokenizer()
        assert tokenizer is not None

    def test_tokenizer_has_vocab_size(self):
        """Test that tokenizer has vocab_size attribute."""
        tokenizer = CharacterTokenizer()
        tokenizer.fit("hello")
        assert hasattr(tokenizer, 'vocab_size')
        assert tokenizer.vocab_size > 0

    def test_tokenizer_has_special_tokens(self):
        """Test that tokenizer has special tokens."""
        tokenizer = CharacterTokenizer()
        tokenizer.fit("hello")
        assert hasattr(tokenizer, 'pad_token')
        assert hasattr(tokenizer, 'unk_token')


class TestTokenizerFit:
    """Tests for fitting tokenizer on text."""

    def test_fit_builds_vocabulary(self):
        """Test that fit builds character vocabulary."""
        tokenizer = CharacterTokenizer()
        tokenizer.fit("hello world")
        assert tokenizer.vocab_size > 0

    def test_fit_unique_chars(self):
        """Test that vocabulary contains unique characters."""
        tokenizer = CharacterTokenizer()
        tokenizer.fit("aaa bbb ccc")
        # Should have: a, b, c, space + special tokens
        assert tokenizer.vocab_size >= 4

    def test_fit_returns_self(self):
        """Test that fit returns self for chaining."""
        tokenizer = CharacterTokenizer()
        result = tokenizer.fit("hello")
        assert result is tokenizer

    def test_fit_creates_char_to_idx(self):
        """Test that fit creates char to index mapping."""
        tokenizer = CharacterTokenizer()
        tokenizer.fit("abc")
        assert hasattr(tokenizer, 'char_to_idx')
        assert 'a' in tokenizer.char_to_idx
        assert 'b' in tokenizer.char_to_idx
        assert 'c' in tokenizer.char_to_idx

    def test_fit_creates_idx_to_char(self):
        """Test that fit creates index to char mapping."""
        tokenizer = CharacterTokenizer()
        tokenizer.fit("abc")
        assert hasattr(tokenizer, 'idx_to_char')
        assert len(tokenizer.idx_to_char) == tokenizer.vocab_size


class TestTokenizerEncode:
    """Tests for encoding text to tokens."""

    def test_encode_returns_list(self):
        """Test that encode returns a list of integers."""
        tokenizer = CharacterTokenizer()
        tokenizer.fit("hello")
        tokens = tokenizer.encode("hello")
        assert isinstance(tokens, list)
        assert all(isinstance(t, int) for t in tokens)

    def test_encode_length_matches_input(self):
        """Test that encoded length matches input length."""
        tokenizer = CharacterTokenizer()
        text = "hello"
        tokenizer.fit(text)
        tokens = tokenizer.encode(text)
        assert len(tokens) == len(text)

    def test_encode_same_char_same_token(self):
        """Test that same characters get same token."""
        tokenizer = CharacterTokenizer()
        tokenizer.fit("aaa")
        tokens = tokenizer.encode("aaa")
        assert tokens[0] == tokens[1] == tokens[2]

    def test_encode_different_chars_different_tokens(self):
        """Test that different characters get different tokens."""
        tokenizer = CharacterTokenizer()
        tokenizer.fit("abc")
        tokens = tokenizer.encode("abc")
        assert tokens[0] != tokens[1]
        assert tokens[1] != tokens[2]

    def test_encode_unknown_char(self):
        """Test that unknown characters get UNK token."""
        tokenizer = CharacterTokenizer()
        tokenizer.fit("abc")
        tokens = tokenizer.encode("xyz")
        # All should be UNK token
        assert tokens[0] == tokens[1] == tokens[2]


class TestTokenizerDecode:
    """Tests for decoding tokens back to text."""

    def test_decode_returns_string(self):
        """Test that decode returns a string."""
        tokenizer = CharacterTokenizer()
        tokenizer.fit("hello")
        tokens = tokenizer.encode("hello")
        text = tokenizer.decode(tokens)
        assert isinstance(text, str)

    def test_encode_decode_roundtrip(self):
        """Test that encoding then decoding returns original text."""
        tokenizer = CharacterTokenizer()
        original = "hello world"
        tokenizer.fit(original)
        tokens = tokenizer.encode(original)
        decoded = tokenizer.decode(tokens)
        assert decoded == original

    def test_decode_handles_special_tokens(self):
        """Test that decode handles special tokens gracefully."""
        tokenizer = CharacterTokenizer()
        tokenizer.fit("abc")
        # Decode with unknown indices
        tokens = [0, 1, 2]  # May include special tokens
        text = tokenizer.decode(tokens)
        assert isinstance(text, str)


class TestTokenizerBatchOperations:
    """Tests for batch encoding/decoding."""

    def test_encode_batch(self):
        """Test encoding multiple texts at once."""
        tokenizer = CharacterTokenizer()
        tokenizer.fit("hello world")
        texts = ["hello", "world"]
        batch = tokenizer.encode_batch(texts)
        assert len(batch) == 2
        assert all(isinstance(tokens, list) for tokens in batch)

    def test_decode_batch(self):
        """Test decoding multiple token sequences at once."""
        tokenizer = CharacterTokenizer()
        tokenizer.fit("hello world")
        texts = ["hello", "world"]
        batch = tokenizer.encode_batch(texts)
        decoded = tokenizer.decode_batch(batch)
        assert decoded == texts


class TestTokenizerPadding:
    """Tests for padding functionality."""

    def test_pad_sequence(self):
        """Test padding a sequence to specified length."""
        tokenizer = CharacterTokenizer()
        tokenizer.fit("hello")
        tokens = tokenizer.encode("hi")
        padded = tokenizer.pad(tokens, max_length=10)
        assert len(padded) == 10

    def test_pad_uses_pad_token(self):
        """Test that padding uses the pad token."""
        tokenizer = CharacterTokenizer()
        tokenizer.fit("hello")
        tokens = tokenizer.encode("hi")
        padded = tokenizer.pad(tokens, max_length=10)
        # Last elements should be pad token
        pad_id = tokenizer.char_to_idx[tokenizer.pad_token]
        assert padded[-1] == pad_id

    def test_truncate_sequence(self):
        """Test truncating a sequence to max length."""
        tokenizer = CharacterTokenizer()
        tokenizer.fit("hello world")
        tokens = tokenizer.encode("hello world")
        truncated = tokenizer.pad(tokens, max_length=5)
        assert len(truncated) == 5


class TestTokenizerSaveLoad:
    """Tests for saving and loading tokenizer."""

    def test_save_tokenizer(self, tmp_path):
        """Test saving tokenizer to file."""
        tokenizer = CharacterTokenizer()
        tokenizer.fit("hello world")
        path = tmp_path / "tokenizer.json"
        tokenizer.save(str(path))
        assert path.exists()

    def test_load_tokenizer(self, tmp_path):
        """Test loading tokenizer from file."""
        tokenizer = CharacterTokenizer()
        tokenizer.fit("hello world")
        path = tmp_path / "tokenizer.json"
        tokenizer.save(str(path))

        loaded = CharacterTokenizer.load(str(path))
        assert loaded.vocab_size == tokenizer.vocab_size

    def test_loaded_tokenizer_works(self, tmp_path):
        """Test that loaded tokenizer encodes/decodes correctly."""
        tokenizer = CharacterTokenizer()
        tokenizer.fit("hello world")
        path = tmp_path / "tokenizer.json"
        tokenizer.save(str(path))

        loaded = CharacterTokenizer.load(str(path))
        original = "hello"
        assert loaded.decode(loaded.encode(original)) == original
