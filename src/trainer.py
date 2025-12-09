"""
Training Utilities for Language Model
Training loop with mixed precision support and CUDA acceleration.
"""
import os
import time
import math
import torch
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler
from torch.utils.data import DataLoader
from typing import Dict, Optional, Callable
from tqdm import tqdm

from .transformer import GPTLanguageModel


class Trainer:
    """Trainer for GPT Language Model with mixed precision and CUDA support."""

    def __init__(
        self,
        model: GPTLanguageModel,
        train_loader: DataLoader,
        val_loader: DataLoader,
        lr: float = 3e-4,
        weight_decay: float = 0.1,
        warmup_steps: int = 100,
        max_steps: Optional[int] = None,
        grad_clip: float = 1.0,
        use_amp: bool = True,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        """
        Initialize trainer.

        Args:
            model: GPT model to train
            train_loader: Training data loader
            val_loader: Validation data loader
            lr: Learning rate
            weight_decay: Weight decay for AdamW
            warmup_steps: Number of warmup steps
            max_steps: Maximum training steps (None for epoch-based)
            grad_clip: Gradient clipping value
            use_amp: Use automatic mixed precision
            device: Device to train on
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.grad_clip = grad_clip
        self.use_amp = use_amp and device == "cuda"
        self.max_steps = max_steps
        self.warmup_steps = warmup_steps
        self.lr = lr

        # Optimizer
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
            betas=(0.9, 0.95)
        )

        # Mixed precision scaler
        self.scaler = GradScaler() if self.use_amp else None

        # Metrics tracking
        self.train_losses = []
        self.val_losses = []
        self.step = 0

    def get_lr(self) -> float:
        """Get current learning rate with warmup and cosine decay."""
        if self.step < self.warmup_steps:
            return self.lr * self.step / max(1, self.warmup_steps)

        if self.max_steps is None:
            return self.lr

        # Cosine decay
        progress = (self.step - self.warmup_steps) / max(1, self.max_steps - self.warmup_steps)
        return self.lr * 0.5 * (1.0 + math.cos(math.pi * progress))

    def update_lr(self):
        """Update learning rate in optimizer."""
        lr = self.get_lr()
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr
        return lr

    @torch.no_grad()
    def evaluate(self) -> float:
        """
        Evaluate model on validation set.

        Returns:
            Average validation loss
        """
        self.model.eval()
        total_loss = 0.0
        num_batches = 0

        for x, y in self.val_loader:
            x, y = x.to(self.device), y.to(self.device)

            if self.use_amp:
                with autocast():
                    loss = self.model.compute_loss(x, y)
            else:
                loss = self.model.compute_loss(x, y)

            total_loss += loss.item()
            num_batches += 1

            if num_batches >= 50:  # Limit eval batches
                break

        self.model.train()
        return total_loss / max(1, num_batches)

    def train_step(self, x: torch.Tensor, y: torch.Tensor) -> float:
        """
        Single training step.

        Args:
            x: Input tokens
            y: Target tokens

        Returns:
            Training loss
        """
        self.update_lr()

        if self.use_amp:
            with autocast():
                loss = self.model.compute_loss(x, y)

            self.scaler.scale(loss).backward()

            # Gradient clipping
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)

            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            loss = self.model.compute_loss(x, y)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.optimizer.step()

        self.optimizer.zero_grad(set_to_none=True)
        self.step += 1

        return loss.item()

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """
        Train for one epoch.

        Args:
            epoch: Current epoch number

        Returns:
            Dictionary with training metrics
        """
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        start_time = time.time()

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}")
        for x, y in pbar:
            x, y = x.to(self.device), y.to(self.device)

            loss = self.train_step(x, y)
            total_loss += loss
            num_batches += 1

            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss:.4f}',
                'lr': f'{self.get_lr():.2e}',
                'step': self.step
            })

            if self.max_steps and self.step >= self.max_steps:
                break

        elapsed = time.time() - start_time
        avg_loss = total_loss / max(1, num_batches)
        self.train_losses.append(avg_loss)

        return {
            'train_loss': avg_loss,
            'elapsed_time': elapsed,
            'steps': self.step
        }

    def train(
        self,
        epochs: int = 10,
        eval_interval: int = 1,
        save_path: Optional[str] = None,
        callback: Optional[Callable] = None
    ) -> Dict[str, list]:
        """
        Full training loop.

        Args:
            epochs: Number of epochs
            eval_interval: Evaluate every N epochs
            save_path: Path to save best model
            callback: Optional callback after each epoch

        Returns:
            Dictionary with training history
        """
        best_val_loss = float('inf')
        history = {'train_loss': [], 'val_loss': [], 'perplexity': []}

        print(f"Training on {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        print(f"Mixed precision: {self.use_amp}")
        print()

        for epoch in range(1, epochs + 1):
            # Train
            metrics = self.train_epoch(epoch)
            history['train_loss'].append(metrics['train_loss'])

            # Evaluate
            if epoch % eval_interval == 0:
                val_loss = self.evaluate()
                perplexity = math.exp(min(val_loss, 20))  # Cap to avoid overflow
                history['val_loss'].append(val_loss)
                history['perplexity'].append(perplexity)

                print(f"Epoch {epoch}: train_loss={metrics['train_loss']:.4f}, "
                      f"val_loss={val_loss:.4f}, perplexity={perplexity:.2f}, "
                      f"time={metrics['elapsed_time']:.1f}s")

                # Save best model
                if save_path and val_loss < best_val_loss:
                    best_val_loss = val_loss
                    torch.save({
                        'model_state_dict': self.model.state_dict(),
                        'optimizer_state_dict': self.optimizer.state_dict(),
                        'step': self.step,
                        'val_loss': val_loss,
                        'perplexity': perplexity
                    }, save_path)
                    print(f"  Saved best model (val_loss={val_loss:.4f})")

            # Callback
            if callback:
                callback(epoch, metrics, history)

            if self.max_steps and self.step >= self.max_steps:
                break

        return history

    def generate_sample(
        self,
        tokenizer,
        prompt: str = "",
        max_tokens: int = 100,
        temperature: float = 0.8
    ) -> str:
        """
        Generate sample text.

        Args:
            tokenizer: Tokenizer for encoding/decoding
            prompt: Starting prompt
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature

        Returns:
            Generated text
        """
        self.model.eval()

        if prompt:
            tokens = tokenizer.encode(prompt)
        else:
            tokens = [tokenizer.char_to_idx.get(' ', 0)]

        x = torch.tensor([tokens], dtype=torch.long, device=self.device)

        with torch.no_grad():
            generated = self.model.generate(x, max_tokens, temperature=temperature)

        text = tokenizer.decode(generated[0].tolist())
        self.model.train()

        return text
