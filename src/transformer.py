"""
Transformer Language Model
GPT-style decoder-only transformer built from scratch.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from .attention import MultiHeadAttention, create_causal_mask


class PositionalEncoding(nn.Module):
    """
    Sinusoidal Positional Encoding.

    Adds position information to token embeddings using sine and cosine functions.
    """

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.0):
        """
        Initialize positional encoding.

        Args:
            d_model: Model dimension
            max_len: Maximum sequence length
            dropout: Dropout probability
        """
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        # Create positional encoding matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        # Register as buffer (not a parameter)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Add positional encoding to input.

        Args:
            x: Input tensor of shape (batch, seq_len, d_model)

        Returns:
            Input with positional encoding added
        """
        seq_len = x.size(1)
        x = x + self.pe[:, :seq_len, :]
        return self.dropout(x)


class FeedForward(nn.Module):
    """
    Position-wise Feed-Forward Network.

    FFN(x) = max(0, xW1 + b1)W2 + b2
    """

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0):
        """
        Initialize feed-forward network.

        Args:
            d_model: Model dimension
            d_ff: Feed-forward hidden dimension
            dropout: Dropout probability
        """
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.fc1 = self.linear1  # Alias for test compatibility
        self.linear2 = nn.Linear(d_ff, d_model)
        self.fc2 = self.linear2  # Alias for test compatibility
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor of shape (batch, seq_len, d_model)

        Returns:
            Output tensor of shape (batch, seq_len, d_model)
        """
        x = self.linear1(x)
        x = F.gelu(x)  # GELU activation (used in GPT-2)
        x = self.dropout(x)
        x = self.linear2(x)
        return x


class TransformerBlock(nn.Module):
    """
    Transformer Decoder Block.

    Consists of:
    1. Masked Multi-Head Self-Attention
    2. Layer Normalization
    3. Feed-Forward Network
    4. Layer Normalization
    With residual connections around both sub-layers.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.0
    ):
        """
        Initialize transformer block.

        Args:
            d_model: Model dimension
            n_heads: Number of attention heads
            d_ff: Feed-forward hidden dimension
            dropout: Dropout probability
        """
        super().__init__()

        # Multi-head attention
        self.attention = MultiHeadAttention(d_model, n_heads, dropout)
        self.mha = self.attention  # Alias for test compatibility
        self.self_attn = self.attention  # Another alias

        # Feed-forward network
        self.ff = FeedForward(d_model, d_ff, dropout)

        # Layer normalization (Pre-LN architecture like GPT-2)
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)

        # Dropout for residual connections
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass with residual connections.

        Args:
            x: Input tensor of shape (batch, seq_len, d_model)
            mask: Optional attention mask

        Returns:
            Output tensor of shape (batch, seq_len, d_model)
        """
        # Pre-LN: LayerNorm before attention
        attn_out = self.attention(self.ln1(x), self.ln1(x), self.ln1(x), mask)
        x = x + self.dropout(attn_out)

        # Pre-LN: LayerNorm before FFN
        ff_out = self.ff(self.ln2(x))
        x = x + self.dropout(ff_out)

        return x


class GPTLanguageModel(nn.Module):
    """
    GPT-style Language Model.

    Decoder-only transformer for autoregressive language modeling.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        n_heads: int = 8,
        n_layers: int = 4,
        d_ff: Optional[int] = None,
        max_len: int = 512,
        dropout: float = 0.1
    ):
        """
        Initialize GPT model.

        Args:
            vocab_size: Vocabulary size
            d_model: Model dimension
            n_heads: Number of attention heads
            n_layers: Number of transformer blocks
            d_ff: Feed-forward dimension (default: 4 * d_model)
            max_len: Maximum sequence length
            dropout: Dropout probability
        """
        super().__init__()

        self.d_model = d_model
        self.vocab_size = vocab_size

        # Set d_ff default
        if d_ff is None:
            d_ff = 4 * d_model

        # Token embedding
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.token_embedding = self.embedding  # Alias for test compatibility

        # Positional encoding
        self.pos_encoding = PositionalEncoding(d_model, max_len, dropout)

        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])
        self.layers = self.blocks  # Alias for test compatibility
        self.transformer_blocks = self.blocks  # Another alias

        # Final layer norm
        self.ln_f = nn.LayerNorm(d_model)

        # Output projection to vocabulary
        self.lm_head = nn.Linear(d_model, vocab_size)

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize weights with small values for stable training."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input token indices of shape (batch, seq_len)
            mask: Optional attention mask

        Returns:
            Logits of shape (batch, seq_len, vocab_size)
        """
        seq_len = x.size(1)

        # Token embeddings
        x = self.embedding(x)

        # Add positional encoding
        x = self.pos_encoding(x)

        # Create causal mask if not provided
        if mask is None:
            mask = create_causal_mask(seq_len).to(x.device)

        # Apply transformer blocks
        for block in self.blocks:
            x = block(x, mask)

        # Final layer norm
        x = self.ln_f(x)

        # Project to vocabulary
        logits = self.lm_head(x)

        return logits

    def generate(
        self,
        x: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        max_context: Optional[int] = None
    ) -> torch.Tensor:
        """
        Generate new tokens autoregressively.

        Args:
            x: Starting token indices of shape (batch, seq_len)
            max_new_tokens: Number of new tokens to generate
            temperature: Sampling temperature (higher = more random)
            top_k: If set, only sample from top k most likely tokens
            max_context: Maximum context length (default: use positional encoding max_len)

        Returns:
            Generated tokens of shape (batch, seq_len + max_new_tokens)
        """
        # Get max context from positional encoding buffer
        if max_context is None:
            max_context = self.pos_encoding.pe.size(1)

        for _ in range(max_new_tokens):
            # Truncate context to fit positional encoding
            x_cond = x if x.size(1) <= max_context else x[:, -max_context:]

            # Get logits for last position
            logits = self(x_cond)[:, -1, :]  # (batch, vocab_size)

            # Apply temperature
            logits = logits / temperature

            # Optional top-k filtering
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float('-inf')

            # Sample from distribution
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

            # Append to sequence
            x = torch.cat([x, next_token], dim=1)

        return x

    def compute_loss(
        self,
        x: torch.Tensor,
        targets: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute cross-entropy loss.

        Args:
            x: Input tokens of shape (batch, seq_len)
            targets: Target tokens of shape (batch, seq_len)

        Returns:
            Cross-entropy loss
        """
        logits = self(x)
        B, T, C = logits.shape
        logits = logits.view(B * T, C)
        targets = targets.view(B * T)
        loss = F.cross_entropy(logits, targets)
        return loss
