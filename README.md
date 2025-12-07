# Transformer Language Model from Scratch

A complete implementation of a transformer-based language model built from the ground up using PyTorch with CUDA acceleration, mixed precision training, and advanced optimization techniques. This project demonstrates deep understanding of attention mechanisms and modern NLP architectures.

## Development Philosophy

### Test-Driven Development (TDD)
This project follows strict TDD principles with comprehensive test coverage for:
- Attention mechanism correctness (multi-head, scaled dot-product)
- Layer normalization and residual connections
- Position encoding implementation
- Gradient flow through transformer blocks
- Memory efficiency in batched operations
- Tokenization and vocabulary consistency

### Bayesian Optimization
Implements Bayesian optimization for architecture search:
- Optimal number of layers and attention heads
- Hidden dimension and feedforward network size
- Dropout rates and learning rate schedules
- Batch size and sequence length tuning
- Warmup steps and optimizer hyperparameters

### Hardware Optimization
Leverages RTX 5080 and Intel Core Ultra 9 285K for efficient training:
- Mixed precision (FP16/BF16) training for faster computation
- Gradient accumulation for large effective batch sizes
- Flash Attention for memory-efficient attention computation
- Multi-core data loading and preprocessing
- Efficient tensor operations leveraging CUDA cores

## Project Overview

This project implements a transformer architecture from scratch, including self-attention mechanisms, position encodings, and layer normalization. The model is trained on text data for next-token prediction, demonstrating fundamental understanding of modern NLP techniques.

**Key Features:**
- Complete transformer architecture implementation
- Multi-head self-attention from scratch
- Mixed precision training (FP16/BF16)
- Custom tokenization and vocabulary building
- Gradient checkpointing for memory efficiency
- Training loop with learning rate scheduling
- Text generation with various sampling strategies

## Hardware Optimization

### GPU: NVIDIA RTX 5080
**Specifications:** 10,752 CUDA cores | 16GB GDDR7 | Blackwell Architecture

**Mixed Precision Training with Tensor Cores:**
```python
import torch
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler

class TransformerLM(nn.Module):
    def __init__(self, vocab_size, d_model=768, n_heads=12, n_layers=12):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model)
        self.layers = nn.ModuleList([
            TransformerBlock(d_model, n_heads)
            for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, x):
        # Use BF16 for better numerical stability on Blackwell
        with autocast(dtype=torch.bfloat16):
            x = self.embedding(x) + self.pos_encoding(x)
            for layer in self.layers:
                x = layer(x)
            x = self.ln_f(x)
            logits = self.lm_head(x)
        return logits

# Training loop optimized for RTX 5080
def train_epoch(model, dataloader, optimizer, device):
    scaler = GradScaler()  # For mixed precision
    model.train()

    for batch_idx, (input_ids, labels) in enumerate(dataloader):
        input_ids = input_ids.to(device)
        labels = labels.to(device)

        # Forward pass with automatic mixed precision
        with autocast(dtype=torch.bfloat16):
            logits = model(input_ids)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                labels.view(-1)
            )

        # Scaled backward pass
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)  # More efficient

    return loss.item()
```

**Flash Attention Implementation:**
```python
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

class OptimizedAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x, mask=None):
        batch_size, seq_len, d_model = x.shape

        # Project and reshape for multi-head attention
        q = self.q_proj(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)

        # Use Flash Attention (optimized for RTX 5080)
        # SDPA uses Blackwell's 4th gen Tensor Cores efficiently
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
            attn_output = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=mask,
                dropout_p=0.1 if self.training else 0.0,
                is_causal=True  # For autoregressive generation
            )

        # Reshape and project output
        attn_output = attn_output.transpose(1, 2).contiguous().view(
            batch_size, seq_len, d_model
        )
        return self.out_proj(attn_output)
```

**Gradient Checkpointing for Large Models:**
```python
from torch.utils.checkpoint import checkpoint

class MemoryEfficientTransformer(nn.Module):
    def __init__(self, vocab_size, d_model=1024, n_heads=16, n_layers=24):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([
            TransformerBlock(d_model, n_heads)
            for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, x):
        x = self.embedding(x)

        # Use gradient checkpointing to trade compute for memory
        # Allows training larger models on 16GB GDDR7
        for layer in self.layers:
            x = checkpoint(layer, x, use_reentrant=False)

        x = self.ln_f(x)
        logits = self.lm_head(x)
        return logits

# Calculate optimal batch size for RTX 5080
def calculate_optimal_batch_size(seq_length, d_model, n_layers):
    """
    Estimate batch size that fits in 16GB GDDR7
    Accounts for model parameters, activations, and gradients
    """
    bytes_per_param = 4  # FP32 parameters
    bytes_per_activation = 2  # BF16 activations

    # Model memory
    params_per_layer = 4 * d_model * d_model  # Q, K, V, O projections + FFN
    total_params = params_per_layer * n_layers
    model_memory = total_params * bytes_per_param

    # Activation memory per sample
    activation_per_sample = seq_length * d_model * n_layers * bytes_per_activation

    # Available memory (14GB usable from 16GB)
    available = 14 * 1024**3
    safety_factor = 0.7

    batch_size = int((available * safety_factor - model_memory) / activation_per_sample)
    return max(1, batch_size)
```

### CPU: Intel Core Ultra 9 285K
**Specifications:** 24 cores (8P+16E) | 5.7GHz Boost | 36MB Cache

**Parallel Data Loading and Tokenization:**
```python
import torch
from torch.utils.data import DataLoader, Dataset
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

class TextDataset(Dataset):
    def __init__(self, texts, tokenizer, max_length=512):
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        tokens = self.tokenizer.encode(text, max_length=self.max_length)
        return torch.tensor(tokens[:-1]), torch.tensor(tokens[1:])

# Optimized DataLoader for 24 cores
def create_dataloader(texts, tokenizer, batch_size=32):
    dataset = TextDataset(texts, tokenizer)

    # Use all 24 cores for data loading
    # P-cores handle complex tokenization, E-cores handle I/O
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=24,  # Utilize all cores
        pin_memory=True,  # Faster GPU transfer
        persistent_workers=True,  # Reuse worker processes
        prefetch_factor=2  # Prefetch 2 batches per worker
    )
    return dataloader

# Parallel text preprocessing
def parallel_text_preprocessing(texts, n_cores=24):
    """Preprocess large text corpora in parallel"""
    def clean_text(text):
        # Remove special characters, normalize whitespace
        text = text.lower().strip()
        text = ' '.join(text.split())
        return text

    # Distribute across all 24 cores
    with ProcessPoolExecutor(max_workers=n_cores) as executor:
        cleaned_texts = list(executor.map(clean_text, texts))

    return cleaned_texts
```

**Parallel Vocabulary Building:**
```python
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np

class ParallelTokenizer:
    def __init__(self, vocab_size=50000):
        self.vocab_size = vocab_size
        self.token_to_id = {}
        self.id_to_token = {}

    def build_vocabulary(self, texts, n_cores=24):
        """Build vocabulary using all 24 cores"""
        def count_tokens_chunk(text_chunk):
            counter = Counter()
            for text in text_chunk:
                tokens = text.split()
                counter.update(tokens)
            return counter

        # Split texts into chunks for parallel processing
        chunk_size = len(texts) // n_cores
        chunks = [texts[i:i+chunk_size] for i in range(0, len(texts), chunk_size)]

        # Process chunks in parallel
        with ProcessPoolExecutor(max_workers=n_cores) as executor:
            counters = list(executor.map(count_tokens_chunk, chunks))

        # Merge counters
        total_counter = Counter()
        for counter in counters:
            total_counter.update(counter)

        # Build vocabulary from most common tokens
        most_common = total_counter.most_common(self.vocab_size)
        self.token_to_id = {token: idx for idx, (token, _) in enumerate(most_common)}
        self.id_to_token = {idx: token for token, idx in self.token_to_id.items()}

    def encode(self, text, max_length=512):
        """Encode text to token IDs"""
        tokens = text.split()[:max_length]
        return [self.token_to_id.get(token, 0) for token in tokens]
```

**CPU-GPU Pipeline Optimization:**
```python
import torch
import threading
from queue import Queue

class OptimizedTrainingPipeline:
    def __init__(self, model, device='cuda'):
        self.model = model.to(device)
        self.device = device
        self.batch_queue = Queue(maxsize=3)

    def cpu_preprocessing_thread(self, dataloader):
        """Run on CPU cores for data preprocessing"""
        for batch in dataloader:
            # CPU handles tokenization, padding, batching (24 cores)
            input_ids, labels = batch

            # Transfer to GPU asynchronously
            input_ids = input_ids.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            self.batch_queue.put((input_ids, labels))

        self.batch_queue.put(None)  # Signal completion

    def train(self, dataloader, optimizer, epochs=10):
        """Coordinate CPU preprocessing with GPU training"""
        for epoch in range(epochs):
            # Start CPU preprocessing in background
            preprocess_thread = threading.Thread(
                target=self.cpu_preprocessing_thread,
                args=(dataloader,)
            )
            preprocess_thread.start()

            # GPU trains while CPU prepares next batches
            while True:
                batch = self.batch_queue.get()
                if batch is None:
                    break

                input_ids, labels = batch

                # GPU training on RTX 5080
                with autocast(dtype=torch.bfloat16):
                    logits = self.model(input_ids)
                    loss = F.cross_entropy(logits.view(-1, logits.size(-1)),
                                          labels.view(-1))

                loss.backward()
                optimizer.step()
                optimizer.zero_grad()

            preprocess_thread.join()
```

## Project Structure

```
13_language_model/
├── README.md
├── requirements.txt
├── setup.py
├── src/
│   ├── __init__.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── transformer.py       # Main transformer implementation
│   │   ├── attention.py         # Multi-head attention
│   │   ├── embeddings.py        # Token + positional embeddings
│   │   └── layers.py            # Layer norm, FFN, etc.
│   ├── training/
│   │   ├── __init__.py
│   │   ├── trainer.py           # Training loop
│   │   ├── optimization.py      # Optimizers, schedulers
│   │   └── mixed_precision.py   # AMP utilities
│   ├── data/
│   │   ├── __init__.py
│   │   ├── tokenizer.py         # Custom tokenizer
│   │   ├── dataset.py           # Dataset class
│   │   └── preprocessing.py     # Text preprocessing
│   └── generation/
│       ├── __init__.py
│       ├── sampling.py          # Top-k, top-p, temperature
│       └── beam_search.py       # Beam search decoding
├── tests/
│   ├── __init__.py
│   ├── test_attention.py
│   ├── test_transformer.py
│   ├── test_training.py
│   ├── test_tokenizer.py
│   └── test_generation.py
├── notebooks/
│   ├── 01_attention_visualization.ipynb
│   ├── 02_training_demo.ipynb
│   └── 03_text_generation.ipynb
├── data/
│   ├── raw/
│   ├── processed/
│   └── vocabulary/
├── checkpoints/
└── configs/
    ├── model_config.yaml
    └── training_config.yaml
```

## Getting Started

### Prerequisites
```bash
# CUDA Toolkit 12.x
# Python 3.10+
# 16GB+ RAM
# NVIDIA GPU with CUDA support
```

### Installation
```bash
# Clone the repository
git clone <repository-url>
cd 13_language_model

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Quick Start
```python
from src.models.transformer import TransformerLM
from src.data.tokenizer import ParallelTokenizer
from src.training.trainer import Trainer

# Build vocabulary
tokenizer = ParallelTokenizer(vocab_size=50000)
tokenizer.build_vocabulary(texts, n_cores=24)

# Initialize model
model = TransformerLM(
    vocab_size=50000,
    d_model=768,
    n_heads=12,
    n_layers=12
)

# Train with mixed precision
trainer = Trainer(
    model=model,
    tokenizer=tokenizer,
    use_amp=True,  # Enable mixed precision
    device='cuda'
)

trainer.train(
    train_texts=train_texts,
    epochs=10,
    batch_size=32,
    learning_rate=1e-4
)

# Generate text
generated = model.generate(
    prompt="Once upon a time",
    max_length=100,
    temperature=0.8
)
print(generated)
```

### Running Tests
```bash
# Run all tests with coverage
pytest tests/ --cov=src --cov-report=html

# Test attention mechanism
pytest tests/test_attention.py -v

# Test with GPU
pytest tests/ -v -k "gpu"
```

## Expected Results

| Metric | Target | Hardware Benefit |
|--------|--------|------------------|
| Training Speed | 5000 tokens/sec | RTX 5080: Mixed precision + Tensor Cores |
| Model Size | Up to 500M parameters | RTX 5080: 16GB GDDR7 with gradient checkpointing |
| Attention Memory | 80% reduction vs. standard | Flash Attention on Blackwell architecture |
| Data Loading | Zero GPU wait time | Ultra 9: 24-core parallel loading |
| Vocabulary Building | < 30 sec for 1M docs | Ultra 9: 24-way parallel processing |
| Perplexity | < 50 on validation set | Well-optimized hyperparameters |
| Generation Speed | 100 tokens/sec | GPU-optimized inference |
| Training Throughput | 2x vs. FP32 | BF16 mixed precision training |

## Skills Demonstrated

### Deep Learning
- Transformer architecture implementation from scratch
- Multi-head self-attention mechanisms
- Positional encoding strategies
- Layer normalization and residual connections
- Autoregressive language modeling

### GPU Computing
- Mixed precision training (FP16/BF16)
- Flash Attention implementation
- Gradient checkpointing for memory efficiency
- CUDA stream optimization
- Tensor Core utilization

### Natural Language Processing
- Tokenization and vocabulary building
- Text preprocessing pipelines
- Language model training
- Text generation strategies (sampling, beam search)
- Perplexity evaluation

### Software Engineering
- Test-driven development
- Modular architecture design
- Configuration management
- Model checkpointing and versioning
- Comprehensive documentation

### Python & PyTorch
- Custom nn.Module implementations
- Automatic differentiation
- DataLoader optimization
- Mixed precision APIs
- Distributed data parallelism

---

## Overfitting Prevention

### Required Tests
- Train/val perplexity gap < 20%
- Early stopping on validation perplexity
- Dropout impact verification
- Learning rate schedule validation

### Key Checks
```python
# Monitor train/val gap during training
for epoch in range(epochs):
    train_ppl = train_epoch(model)
    val_ppl = validate(model)

    gap = (val_ppl - train_ppl) / train_ppl
    assert gap < 0.20, f"Overfitting: train_ppl={train_ppl:.1f}, val_ppl={val_ppl:.1f}"

# Early stopping on validation perplexity
if val_ppl > best_val_ppl * 1.02:  # 2% threshold
    patience_counter += 1
    if patience_counter >= patience:
        break

# Dropout prevents overfitting
class TransformerLM(nn.Module):
    def __init__(self, ..., dropout=0.1):
        self.dropout = nn.Dropout(dropout)
```

### Language Model Overfitting Risks
- Memorizing training sequences instead of learning patterns
- Train perplexity drops while validation increases
- Generated text copies training data verbatim

## Status

**NOT STARTED**

This project is planned and ready for implementation. The README serves as a comprehensive blueprint for development following TDD principles with hardware-optimized implementations.
