"""
Overfitting prevention tests for language model.
Trains a small model and validates generalization behavior.
"""
import pytest
import torch
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.tokenizer import CharacterTokenizer
from src.transformer import GPTLanguageModel
from src.data import TextDataset, create_dataloaders
from src.trainer import Trainer


@pytest.fixture(scope="module")
def trained_model():
    """Train a small model for overfitting tests."""
    # Use a small repeating text corpus
    text = "To be or not to be that is the question. " * 200
    val_text = "To be or not to be that is the question. " * 50

    tokenizer = CharacterTokenizer()
    tokenizer.fit(text + val_text)

    train_loader, val_loader = create_dataloaders(
        text, val_text, tokenizer,
        block_size=64, batch_size=16
    )

    model = GPTLanguageModel(
        vocab_size=tokenizer.vocab_size,
        d_model=64,
        n_heads=4,
        n_layers=2,
        max_len=64,
        dropout=0.1
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        lr=1e-3,
        device=device,
        use_amp=device == "cuda"
    )

    history = trainer.train(epochs=3, eval_interval=1)

    return model, trainer, tokenizer, history, device


class TestOverfitting:
    """Tests for overfitting prevention."""

    def test_train_val_gap(self, trained_model):
        """Test train/val loss gap is reasonable (< 1.0 for language models)."""
        _, _, _, history, _ = trained_model

        final_train_loss = history['train_loss'][-1]
        final_val_loss = history['val_loss'][-1]
        gap = abs(final_train_loss - final_val_loss)

        assert gap < 1.0, (
            f"Train/val gap too large: train={final_train_loss:.4f}, "
            f"val={final_val_loss:.4f}, gap={gap:.4f}"
        )

    def test_val_loss_decreases(self, trained_model):
        """Test that validation loss decreases during training."""
        _, _, _, history, _ = trained_model

        val_losses = history['val_loss']
        assert len(val_losses) >= 2, "Need at least 2 val loss measurements"
        # Val loss at end should be lower than at start
        assert val_losses[-1] < val_losses[0], (
            f"Val loss did not decrease: start={val_losses[0]:.4f}, "
            f"end={val_losses[-1]:.4f}"
        )

    def test_perplexity_reasonable(self, trained_model):
        """Test that perplexity is in a reasonable range."""
        _, _, _, history, _ = trained_model

        final_perplexity = history['perplexity'][-1]
        # Perplexity should be less than vocab_size (random guessing)
        assert final_perplexity < 100, (
            f"Perplexity too high: {final_perplexity:.2f}"
        )

    def test_generation_stability(self, trained_model):
        """Test model generates consistent-length output across multiple runs."""
        model, trainer, tokenizer, _, device = trained_model

        model.eval()
        prompt = "To be"
        target_tokens = 50

        lengths = []
        for _ in range(5):
            tokens = tokenizer.encode(prompt)
            x = torch.tensor([tokens], dtype=torch.long, device=device)
            with torch.no_grad():
                generated = model.generate(x, max_new_tokens=target_tokens)
            lengths.append(generated.shape[1])

        # All generations should produce exactly the same length
        expected_len = len(tokenizer.encode(prompt)) + target_tokens
        for length in lengths:
            assert length == expected_len, (
                f"Generation length inconsistent: expected {expected_len}, got {length}"
            )

    def test_gradient_norms_stable(self, trained_model):
        """Test that gradient norms are not exploding."""
        model, trainer, tokenizer, _, device = trained_model

        model.train()
        text = "To be or not to be that is the question."
        tokens = tokenizer.encode(text)
        x = torch.tensor([tokens[:-1]], dtype=torch.long, device=device)
        y = torch.tensor([tokens[1:]], dtype=torch.long, device=device)

        model.zero_grad()
        loss = model.compute_loss(x, y)
        loss.backward()

        total_norm = 0.0
        for p in model.parameters():
            if p.grad is not None:
                total_norm += p.grad.data.norm(2).item() ** 2
        total_norm = total_norm ** 0.5

        assert total_norm < 100.0, (
            f"Gradient norm too large: {total_norm:.4f}"
        )
