"""
Attention Mechanisms
Scaled Dot-Product Attention and Multi-Head Attention from scratch.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


def create_causal_mask(seq_len: int) -> torch.Tensor:
    """
    Create a causal (lower triangular) mask for autoregressive attention.

    Args:
        seq_len: Sequence length

    Returns:
        Lower triangular mask of shape (seq_len, seq_len)
    """
    return torch.tril(torch.ones(seq_len, seq_len))


class ScaledDotProductAttention(nn.Module):
    """
    Scaled Dot-Product Attention mechanism.

    Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) * V
    """

    def __init__(self):
        super().__init__()

    def forward(
        self,
        Q: torch.Tensor,
        K: torch.Tensor,
        V: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute scaled dot-product attention.

        Args:
            Q: Query tensor of shape (batch, seq_len, d_k)
            K: Key tensor of shape (batch, seq_len, d_k)
            V: Value tensor of shape (batch, seq_len, d_k)
            mask: Optional mask tensor

        Returns:
            Tuple of (output, attention_weights)
        """
        d_k = Q.size(-1)

        # Compute attention scores: QK^T / sqrt(d_k)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)

        # Apply mask if provided
        if mask is not None:
            # Move mask to same device as scores
            mask = mask.to(scores.device)
            # Mask positions with -inf so they become 0 after softmax
            scores = scores.masked_fill(mask == 0, float('-inf'))

        # Softmax to get attention weights
        weights = F.softmax(scores, dim=-1)

        # Handle NaN from all -inf (shouldn't happen with proper masking)
        weights = torch.nan_to_num(weights, nan=0.0)

        # Apply attention to values
        output = torch.matmul(weights, V)

        return output, weights


class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention mechanism.

    Allows model to attend to information from different representation subspaces.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.0
    ):
        """
        Initialize Multi-Head Attention.

        Args:
            d_model: Model dimension
            n_heads: Number of attention heads
            dropout: Dropout probability

        Raises:
            ValueError: If d_model is not divisible by n_heads
        """
        super().__init__()

        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        # Linear projections for Q, K, V
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)

        # Output projection
        self.W_o = nn.Linear(d_model, d_model)

        # Attention mechanism
        self.attention = ScaledDotProductAttention()

        # Dropout
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute multi-head attention.

        Args:
            query: Query tensor of shape (batch, seq_len, d_model)
            key: Key tensor of shape (batch, seq_len, d_model)
            value: Value tensor of shape (batch, seq_len, d_model)
            mask: Optional mask tensor

        Returns:
            Output tensor of shape (batch, seq_len, d_model)
        """
        batch_size = query.size(0)

        # Linear projections
        Q = self.W_q(query)
        K = self.W_k(key)
        V = self.W_v(value)

        # Reshape to (batch, n_heads, seq_len, d_k)
        Q = Q.view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        K = K.view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)

        # Expand mask for multi-head
        if mask is not None:
            mask = mask.unsqueeze(0).unsqueeze(0)  # (1, 1, seq_len, seq_len)

        # Apply attention
        attn_output, _ = self.attention(Q, K, V, mask)

        # Reshape back to (batch, seq_len, d_model)
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(batch_size, -1, self.d_model)

        # Apply dropout and output projection
        output = self.W_o(self.dropout(attn_output))

        return output
