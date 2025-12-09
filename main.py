"""
Main Training Script for GPT Language Model
Train a character-level GPT on Shakespeare text with CUDA acceleration.
"""
import os
import sys
import json
import torch
import argparse
from datetime import datetime

# Add src to path
sys.path.insert(0, os.path.dirname(__file__))

from src.tokenizer import CharacterTokenizer
from src.transformer import GPTLanguageModel
from src.data import load_shakespeare, create_dataloaders
from src.trainer import Trainer


def main():
    parser = argparse.ArgumentParser(description="Train GPT Language Model")
    parser.add_argument("--epochs", type=int, default=10, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size")
    parser.add_argument("--block_size", type=int, default=256, help="Sequence length")
    parser.add_argument("--d_model", type=int, default=384, help="Model dimension")
    parser.add_argument("--n_heads", type=int, default=6, help="Number of attention heads")
    parser.add_argument("--n_layers", type=int, default=6, help="Number of transformer layers")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--dropout", type=float, default=0.2, help="Dropout rate")
    parser.add_argument("--device", type=str, default="auto", help="Device (auto, cuda, cpu)")
    parser.add_argument("--quick", action="store_true", help="Quick mode for testing")
    args = parser.parse_args()

    # Quick mode for testing
    if args.quick:
        args.epochs = 2
        args.d_model = 128
        args.n_heads = 4
        args.n_layers = 2
        args.block_size = 64
        args.batch_size = 32

    # Device selection
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    print("=" * 60)
    print("GPT Language Model Training")
    print("=" * 60)
    print(f"Device: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"CUDA Version: {torch.version.cuda}")
    print()

    # Load data
    print("Loading Shakespeare dataset...")
    train_text, val_text = load_shakespeare("data")
    print(f"Train size: {len(train_text):,} characters")
    print(f"Val size: {len(val_text):,} characters")
    print()

    # Create tokenizer
    print("Creating tokenizer...")
    tokenizer = CharacterTokenizer()
    tokenizer.fit(train_text + val_text)
    print(f"Vocabulary size: {tokenizer.vocab_size}")
    print()

    # Save tokenizer
    os.makedirs("models", exist_ok=True)
    tokenizer.save("models/tokenizer.json")

    # Create dataloaders
    print("Creating dataloaders...")
    train_loader, val_loader = create_dataloaders(
        train_text,
        val_text,
        tokenizer,
        block_size=args.block_size,
        batch_size=args.batch_size
    )
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    print()

    # Create model
    print("Creating model...")
    model = GPTLanguageModel(
        vocab_size=tokenizer.vocab_size,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        max_len=args.block_size,
        dropout=args.dropout
    )

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")
    print(f"Architecture: d_model={args.d_model}, n_heads={args.n_heads}, n_layers={args.n_layers}")
    print()

    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        lr=args.lr,
        device=device
    )

    # Train
    print("=" * 60)
    print("Training")
    print("=" * 60)
    history = trainer.train(
        epochs=args.epochs,
        eval_interval=1,
        save_path="models/best_model.pt"
    )

    # Final evaluation
    print()
    print("=" * 60)
    print("Final Results")
    print("=" * 60)

    final_val_loss = history['val_loss'][-1] if history['val_loss'] else float('inf')
    final_perplexity = history['perplexity'][-1] if history['perplexity'] else float('inf')

    print(f"Final Validation Loss: {final_val_loss:.4f}")
    print(f"Final Perplexity: {final_perplexity:.2f}")
    print()

    # Generate samples
    print("=" * 60)
    print("Sample Generation")
    print("=" * 60)

    prompts = ["ROMEO:", "To be or not", "The king"]
    for prompt in prompts:
        print(f"\nPrompt: '{prompt}'")
        print("-" * 40)
        sample = trainer.generate_sample(tokenizer, prompt, max_tokens=200, temperature=0.8)
        print(sample[:500])  # Limit output
        print()

    # Save results
    results = {
        'timestamp': datetime.now().isoformat(),
        'device': device,
        'params': n_params,
        'config': {
            'd_model': args.d_model,
            'n_heads': args.n_heads,
            'n_layers': args.n_layers,
            'block_size': args.block_size,
            'dropout': args.dropout,
            'lr': args.lr,
            'epochs': args.epochs,
            'batch_size': args.batch_size
        },
        'final_val_loss': final_val_loss,
        'final_perplexity': final_perplexity,
        'history': {
            'train_loss': history['train_loss'],
            'val_loss': history['val_loss'],
            'perplexity': history['perplexity']
        }
    }

    with open("models/training_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print("=" * 60)
    print(f"Model saved to models/best_model.pt")
    print(f"Results saved to models/training_results.json")
    print("=" * 60)

    return final_val_loss, final_perplexity


if __name__ == "__main__":
    main()
