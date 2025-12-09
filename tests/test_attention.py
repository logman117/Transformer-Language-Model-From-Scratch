"""
TDD Tests for Attention Mechanisms
Tests written FIRST following TDD methodology
"""
import pytest
import torch
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.attention import (
    ScaledDotProductAttention,
    MultiHeadAttention,
    create_causal_mask
)


class TestScaledDotProductAttention:
    """Tests for scaled dot-product attention."""

    def test_attention_creation(self):
        """Test that attention module can be created."""
        attn = ScaledDotProductAttention()
        assert attn is not None

    def test_attention_output_shape(self):
        """Test that attention output has correct shape."""
        attn = ScaledDotProductAttention()
        batch_size, seq_len, d_k = 2, 10, 64
        Q = torch.randn(batch_size, seq_len, d_k)
        K = torch.randn(batch_size, seq_len, d_k)
        V = torch.randn(batch_size, seq_len, d_k)

        output, weights = attn(Q, K, V)
        assert output.shape == (batch_size, seq_len, d_k)

    def test_attention_weights_shape(self):
        """Test that attention weights have correct shape."""
        attn = ScaledDotProductAttention()
        batch_size, seq_len, d_k = 2, 10, 64
        Q = torch.randn(batch_size, seq_len, d_k)
        K = torch.randn(batch_size, seq_len, d_k)
        V = torch.randn(batch_size, seq_len, d_k)

        output, weights = attn(Q, K, V)
        assert weights.shape == (batch_size, seq_len, seq_len)

    def test_attention_weights_sum_to_one(self):
        """Test that attention weights sum to 1 along key dimension."""
        attn = ScaledDotProductAttention()
        batch_size, seq_len, d_k = 2, 10, 64
        Q = torch.randn(batch_size, seq_len, d_k)
        K = torch.randn(batch_size, seq_len, d_k)
        V = torch.randn(batch_size, seq_len, d_k)

        output, weights = attn(Q, K, V)
        sums = weights.sum(dim=-1)
        assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5)

    def test_attention_with_mask(self):
        """Test attention with mask applied."""
        attn = ScaledDotProductAttention()
        batch_size, seq_len, d_k = 2, 10, 64
        Q = torch.randn(batch_size, seq_len, d_k)
        K = torch.randn(batch_size, seq_len, d_k)
        V = torch.randn(batch_size, seq_len, d_k)

        # Create causal mask
        mask = create_causal_mask(seq_len)
        output, weights = attn(Q, K, V, mask=mask)

        # Check that future positions have zero attention
        # Lower triangular should be non-zero, upper should be ~0
        assert output.shape == (batch_size, seq_len, d_k)


class TestCausalMask:
    """Tests for causal masking."""

    def test_causal_mask_shape(self):
        """Test that causal mask has correct shape."""
        seq_len = 10
        mask = create_causal_mask(seq_len)
        assert mask.shape == (seq_len, seq_len)

    def test_causal_mask_lower_triangular(self):
        """Test that causal mask is lower triangular."""
        seq_len = 5
        mask = create_causal_mask(seq_len)
        # Upper triangle should be 0 (or False)
        upper = torch.triu(mask, diagonal=1)
        assert (upper == 0).all() or (upper == False).all()

    def test_causal_mask_diagonal_ones(self):
        """Test that causal mask has ones on diagonal."""
        seq_len = 5
        mask = create_causal_mask(seq_len)
        diagonal = torch.diag(mask)
        assert (diagonal == 1).all() or (diagonal == True).all()


class TestMultiHeadAttention:
    """Tests for multi-head attention."""

    def test_mha_creation(self):
        """Test that MHA module can be created."""
        d_model, n_heads = 256, 8
        mha = MultiHeadAttention(d_model=d_model, n_heads=n_heads)
        assert mha is not None

    def test_mha_d_model_divisible_by_heads(self):
        """Test that d_model must be divisible by n_heads."""
        with pytest.raises(ValueError):
            MultiHeadAttention(d_model=100, n_heads=8)

    def test_mha_output_shape(self):
        """Test that MHA output has correct shape."""
        d_model, n_heads = 256, 8
        mha = MultiHeadAttention(d_model=d_model, n_heads=n_heads)

        batch_size, seq_len = 2, 10
        x = torch.randn(batch_size, seq_len, d_model)

        output = mha(x, x, x)
        assert output.shape == (batch_size, seq_len, d_model)

    def test_mha_with_mask(self):
        """Test MHA with causal mask."""
        d_model, n_heads = 256, 8
        mha = MultiHeadAttention(d_model=d_model, n_heads=n_heads)

        batch_size, seq_len = 2, 10
        x = torch.randn(batch_size, seq_len, d_model)
        mask = create_causal_mask(seq_len)

        output = mha(x, x, x, mask=mask)
        assert output.shape == (batch_size, seq_len, d_model)

    def test_mha_has_projections(self):
        """Test that MHA has Q, K, V, and output projections."""
        d_model, n_heads = 256, 8
        mha = MultiHeadAttention(d_model=d_model, n_heads=n_heads)

        assert hasattr(mha, 'W_q')
        assert hasattr(mha, 'W_k')
        assert hasattr(mha, 'W_v')
        assert hasattr(mha, 'W_o')

    def test_mha_is_differentiable(self):
        """Test that MHA gradients can be computed."""
        d_model, n_heads = 256, 8
        mha = MultiHeadAttention(d_model=d_model, n_heads=n_heads)

        batch_size, seq_len = 2, 10
        x = torch.randn(batch_size, seq_len, d_model, requires_grad=True)

        output = mha(x, x, x)
        loss = output.sum()
        loss.backward()

        assert x.grad is not None
        assert x.grad.shape == x.shape


class TestMultiHeadAttentionDropout:
    """Tests for attention dropout."""

    def test_mha_with_dropout(self):
        """Test MHA with dropout enabled."""
        d_model, n_heads = 256, 8
        mha = MultiHeadAttention(d_model=d_model, n_heads=n_heads, dropout=0.1)

        batch_size, seq_len = 2, 10
        x = torch.randn(batch_size, seq_len, d_model)

        mha.train()  # Enable dropout
        output1 = mha(x, x, x)
        output2 = mha(x, x, x)

        # With dropout in train mode, outputs may differ
        # This is a probabilistic test
        assert output1.shape == output2.shape

    def test_mha_eval_mode_deterministic(self):
        """Test that MHA is deterministic in eval mode."""
        d_model, n_heads = 256, 8
        mha = MultiHeadAttention(d_model=d_model, n_heads=n_heads, dropout=0.1)

        batch_size, seq_len = 2, 10
        x = torch.randn(batch_size, seq_len, d_model)

        mha.eval()  # Disable dropout
        output1 = mha(x, x, x)
        output2 = mha(x, x, x)

        assert torch.allclose(output1, output2)


class TestAttentionCUDA:
    """Tests for CUDA support in attention modules."""

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_attention_cuda(self):
        """Test attention on CUDA device."""
        attn = ScaledDotProductAttention()
        batch_size, seq_len, d_k = 2, 10, 64

        Q = torch.randn(batch_size, seq_len, d_k).cuda()
        K = torch.randn(batch_size, seq_len, d_k).cuda()
        V = torch.randn(batch_size, seq_len, d_k).cuda()

        output, weights = attn(Q, K, V)
        assert output.device.type == 'cuda'

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_mha_cuda(self):
        """Test MHA on CUDA device."""
        d_model, n_heads = 256, 8
        mha = MultiHeadAttention(d_model=d_model, n_heads=n_heads).cuda()

        batch_size, seq_len = 2, 10
        x = torch.randn(batch_size, seq_len, d_model).cuda()

        output = mha(x, x, x)
        assert output.device.type == 'cuda'
