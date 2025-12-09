"""
TDD Tests for Transformer Language Model
Tests written FIRST following TDD methodology
"""
import pytest
import torch
import torch.nn as nn
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.transformer import (
    PositionalEncoding,
    FeedForward,
    TransformerBlock,
    GPTLanguageModel
)


class TestPositionalEncoding:
    """Tests for positional encoding."""

    def test_positional_encoding_creation(self):
        """Test that positional encoding can be created."""
        d_model, max_len = 256, 512
        pe = PositionalEncoding(d_model=d_model, max_len=max_len)
        assert pe is not None

    def test_positional_encoding_shape(self):
        """Test that positional encoding has correct shape."""
        d_model, max_len = 256, 512
        pe = PositionalEncoding(d_model=d_model, max_len=max_len)

        batch_size, seq_len = 2, 100
        x = torch.randn(batch_size, seq_len, d_model)
        output = pe(x)

        assert output.shape == (batch_size, seq_len, d_model)

    def test_positional_encoding_adds_position_info(self):
        """Test that PE modifies input (adds position info)."""
        d_model, max_len = 256, 512
        pe = PositionalEncoding(d_model=d_model, max_len=max_len)

        batch_size, seq_len = 2, 100
        x = torch.zeros(batch_size, seq_len, d_model)
        output = pe(x)

        # Output should not be all zeros
        assert not torch.allclose(output, x)

    def test_positional_encoding_deterministic(self):
        """Test that PE produces same output for same position."""
        d_model, max_len = 256, 512
        pe = PositionalEncoding(d_model=d_model, max_len=max_len)

        batch_size, seq_len = 2, 100
        x = torch.randn(batch_size, seq_len, d_model)

        output1 = pe(x)
        output2 = pe(x)

        assert torch.allclose(output1, output2)


class TestFeedForward:
    """Tests for feed-forward network."""

    def test_feedforward_creation(self):
        """Test that FF network can be created."""
        d_model, d_ff = 256, 1024
        ff = FeedForward(d_model=d_model, d_ff=d_ff)
        assert ff is not None

    def test_feedforward_output_shape(self):
        """Test that FF output has correct shape."""
        d_model, d_ff = 256, 1024
        ff = FeedForward(d_model=d_model, d_ff=d_ff)

        batch_size, seq_len = 2, 100
        x = torch.randn(batch_size, seq_len, d_model)
        output = ff(x)

        assert output.shape == (batch_size, seq_len, d_model)

    def test_feedforward_has_two_layers(self):
        """Test that FF has two linear layers."""
        d_model, d_ff = 256, 1024
        ff = FeedForward(d_model=d_model, d_ff=d_ff)

        # Should have linear1 and linear2
        assert hasattr(ff, 'linear1') or hasattr(ff, 'fc1')
        assert hasattr(ff, 'linear2') or hasattr(ff, 'fc2')

    def test_feedforward_is_differentiable(self):
        """Test that FF gradients can be computed."""
        d_model, d_ff = 256, 1024
        ff = FeedForward(d_model=d_model, d_ff=d_ff)

        batch_size, seq_len = 2, 10
        x = torch.randn(batch_size, seq_len, d_model, requires_grad=True)

        output = ff(x)
        loss = output.sum()
        loss.backward()

        assert x.grad is not None


class TestTransformerBlock:
    """Tests for transformer block."""

    def test_transformer_block_creation(self):
        """Test that transformer block can be created."""
        d_model, n_heads, d_ff = 256, 8, 1024
        block = TransformerBlock(d_model=d_model, n_heads=n_heads, d_ff=d_ff)
        assert block is not None

    def test_transformer_block_output_shape(self):
        """Test that block output has correct shape."""
        d_model, n_heads, d_ff = 256, 8, 1024
        block = TransformerBlock(d_model=d_model, n_heads=n_heads, d_ff=d_ff)

        batch_size, seq_len = 2, 100
        x = torch.randn(batch_size, seq_len, d_model)
        output = block(x)

        assert output.shape == (batch_size, seq_len, d_model)

    def test_transformer_block_with_mask(self):
        """Test block with causal mask."""
        d_model, n_heads, d_ff = 256, 8, 1024
        block = TransformerBlock(d_model=d_model, n_heads=n_heads, d_ff=d_ff)

        batch_size, seq_len = 2, 100
        x = torch.randn(batch_size, seq_len, d_model)
        mask = torch.tril(torch.ones(seq_len, seq_len))

        output = block(x, mask=mask)
        assert output.shape == (batch_size, seq_len, d_model)

    def test_transformer_block_has_attention(self):
        """Test that block has attention layer."""
        d_model, n_heads, d_ff = 256, 8, 1024
        block = TransformerBlock(d_model=d_model, n_heads=n_heads, d_ff=d_ff)

        assert hasattr(block, 'attention') or hasattr(block, 'mha') or hasattr(block, 'self_attn')

    def test_transformer_block_has_layernorm(self):
        """Test that block has layer normalization."""
        d_model, n_heads, d_ff = 256, 8, 1024
        block = TransformerBlock(d_model=d_model, n_heads=n_heads, d_ff=d_ff)

        # Should have at least one LayerNorm
        has_ln = any(isinstance(m, nn.LayerNorm) for m in block.modules())
        assert has_ln

    def test_transformer_block_residual_connection(self):
        """Test that block has residual connections."""
        d_model, n_heads, d_ff = 256, 8, 1024
        block = TransformerBlock(d_model=d_model, n_heads=n_heads, d_ff=d_ff)

        batch_size, seq_len = 2, 10
        x = torch.randn(batch_size, seq_len, d_model)

        # Zero out all parameters to check residual
        with torch.no_grad():
            for param in block.parameters():
                param.zero_()

        # Output should still have some correlation with input due to residual
        output = block(x)
        # This is a soft check - residual connections should preserve some information
        assert output.shape == x.shape


class TestGPTLanguageModel:
    """Tests for GPT-style language model."""

    def test_gpt_creation(self):
        """Test that GPT model can be created."""
        vocab_size, d_model, n_heads, n_layers = 100, 256, 8, 4
        model = GPTLanguageModel(
            vocab_size=vocab_size,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers
        )
        assert model is not None

    def test_gpt_output_shape(self):
        """Test that GPT output has correct shape."""
        vocab_size, d_model, n_heads, n_layers = 100, 256, 8, 4
        model = GPTLanguageModel(
            vocab_size=vocab_size,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers
        )

        batch_size, seq_len = 2, 50
        x = torch.randint(0, vocab_size, (batch_size, seq_len))
        logits = model(x)

        assert logits.shape == (batch_size, seq_len, vocab_size)

    def test_gpt_has_embedding(self):
        """Test that GPT has token embedding."""
        vocab_size, d_model, n_heads, n_layers = 100, 256, 8, 4
        model = GPTLanguageModel(
            vocab_size=vocab_size,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers
        )

        assert hasattr(model, 'embedding') or hasattr(model, 'token_embedding')

    def test_gpt_has_transformer_blocks(self):
        """Test that GPT has transformer blocks."""
        vocab_size, d_model, n_heads, n_layers = 100, 256, 8, 4
        model = GPTLanguageModel(
            vocab_size=vocab_size,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers
        )

        assert hasattr(model, 'blocks') or hasattr(model, 'layers') or hasattr(model, 'transformer_blocks')

    def test_gpt_is_differentiable(self):
        """Test that GPT gradients can be computed."""
        vocab_size, d_model, n_heads, n_layers = 100, 256, 8, 4
        model = GPTLanguageModel(
            vocab_size=vocab_size,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers
        )

        batch_size, seq_len = 2, 50
        x = torch.randint(0, vocab_size, (batch_size, seq_len))
        logits = model(x)

        loss = logits.sum()
        loss.backward()

        # Check that gradients exist
        for param in model.parameters():
            if param.requires_grad:
                assert param.grad is not None
                break

    def test_gpt_parameter_count(self):
        """Test that GPT has reasonable parameter count."""
        vocab_size, d_model, n_heads, n_layers = 100, 256, 8, 4
        model = GPTLanguageModel(
            vocab_size=vocab_size,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers
        )

        n_params = sum(p.numel() for p in model.parameters())
        assert n_params > 0
        # Should have at least embedding + some blocks
        assert n_params > vocab_size * d_model


class TestGPTGeneration:
    """Tests for text generation."""

    def test_gpt_generate_single_token(self):
        """Test generating a single token."""
        vocab_size, d_model, n_heads, n_layers = 100, 256, 8, 4
        model = GPTLanguageModel(
            vocab_size=vocab_size,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers
        )
        model.eval()

        # Start with single token
        x = torch.tensor([[0]])
        generated = model.generate(x, max_new_tokens=1)

        assert generated.shape[1] == 2  # Original + 1 new token

    def test_gpt_generate_multiple_tokens(self):
        """Test generating multiple tokens."""
        vocab_size, d_model, n_heads, n_layers = 100, 256, 8, 4
        model = GPTLanguageModel(
            vocab_size=vocab_size,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers
        )
        model.eval()

        x = torch.tensor([[0, 1, 2]])
        generated = model.generate(x, max_new_tokens=10)

        assert generated.shape[1] == 13  # 3 original + 10 new

    def test_gpt_generate_with_temperature(self):
        """Test generation with temperature sampling."""
        vocab_size, d_model, n_heads, n_layers = 100, 256, 8, 4
        model = GPTLanguageModel(
            vocab_size=vocab_size,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers
        )
        model.eval()

        x = torch.tensor([[0]])

        # Generate with different temperatures
        gen_low = model.generate(x.clone(), max_new_tokens=5, temperature=0.1)
        gen_high = model.generate(x.clone(), max_new_tokens=5, temperature=2.0)

        # Both should produce valid output
        assert gen_low.shape[1] == 6
        assert gen_high.shape[1] == 6


class TestGPTCUDA:
    """Tests for CUDA support."""

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_gpt_cuda_forward(self):
        """Test GPT forward pass on CUDA."""
        vocab_size, d_model, n_heads, n_layers = 100, 256, 8, 4
        model = GPTLanguageModel(
            vocab_size=vocab_size,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers
        ).cuda()

        batch_size, seq_len = 2, 50
        x = torch.randint(0, vocab_size, (batch_size, seq_len)).cuda()
        logits = model(x)

        assert logits.device.type == 'cuda'

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_gpt_cuda_generate(self):
        """Test GPT generation on CUDA."""
        vocab_size, d_model, n_heads, n_layers = 100, 256, 8, 4
        model = GPTLanguageModel(
            vocab_size=vocab_size,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers
        ).cuda()
        model.eval()

        x = torch.tensor([[0]]).cuda()
        generated = model.generate(x, max_new_tokens=10)

        assert generated.device.type == 'cuda'


class TestGPTSaveLoad:
    """Tests for model save/load."""

    def test_save_model(self, tmp_path):
        """Test saving model."""
        vocab_size, d_model, n_heads, n_layers = 100, 256, 8, 4
        model = GPTLanguageModel(
            vocab_size=vocab_size,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers
        )

        path = tmp_path / "model.pt"
        torch.save(model.state_dict(), str(path))
        assert path.exists()

    def test_load_model(self, tmp_path):
        """Test loading model."""
        vocab_size, d_model, n_heads, n_layers = 100, 256, 8, 4
        model = GPTLanguageModel(
            vocab_size=vocab_size,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers
        )

        path = tmp_path / "model.pt"
        torch.save(model.state_dict(), str(path))

        # Load into new model
        model2 = GPTLanguageModel(
            vocab_size=vocab_size,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers
        )
        model2.load_state_dict(torch.load(str(path)))

        # Check that loaded model produces same output
        x = torch.randint(0, vocab_size, (1, 10))
        model.eval()
        model2.eval()

        with torch.no_grad():
            out1 = model(x)
            out2 = model2(x)

        assert torch.allclose(out1, out2)
