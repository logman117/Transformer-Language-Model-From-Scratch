"""
Bayesian Hyperparameter Optimization for GPT Language Model
Uses Optuna with TPE sampler for efficient hyperparameter search.
"""
import os
import sys
import json
import math
import torch
import optuna
from optuna.samplers import TPESampler
from datetime import datetime

# Add src to path
sys.path.insert(0, os.path.dirname(__file__))

from src.tokenizer import CharacterTokenizer
from src.transformer import GPTLanguageModel
from src.data import load_shakespeare, create_dataloaders
from src.trainer import Trainer


def create_model(trial, vocab_size, device):
    """Create model with trial hyperparameters."""
    # Sample hyperparameters
    d_model = trial.suggest_categorical("d_model", [128, 256, 384, 512])
    n_heads = trial.suggest_categorical("n_heads", [4, 6, 8])
    n_layers = trial.suggest_int("n_layers", 2, 8)
    dropout = trial.suggest_float("dropout", 0.0, 0.4, step=0.1)

    # Ensure d_model is divisible by n_heads
    if d_model % n_heads != 0:
        # Adjust n_heads to a valid divisor
        valid_heads = [h for h in [4, 6, 8] if d_model % h == 0]
        n_heads = valid_heads[0] if valid_heads else 4
        trial.set_user_attr("adjusted_n_heads", n_heads)

    model = GPTLanguageModel(
        vocab_size=vocab_size,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        dropout=dropout
    )

    return model.to(device)


def objective(trial, train_loader, val_loader, tokenizer, device, epochs=3):
    """Optuna objective function."""
    # Learning rate
    lr = trial.suggest_float("lr", 1e-5, 1e-3, log=True)
    weight_decay = trial.suggest_float("weight_decay", 0.01, 0.3, log=True)
    block_size = trial.suggest_categorical("block_size", [64, 128, 256])
    batch_size = trial.suggest_categorical("batch_size", [32, 64, 128])

    # Recreate dataloaders with trial block_size and batch_size
    train_text, val_text = load_shakespeare("data")
    train_loader, val_loader = create_dataloaders(
        train_text,
        val_text,
        tokenizer,
        block_size=block_size,
        batch_size=batch_size
    )

    # Create model
    model = create_model(trial, tokenizer.vocab_size, device)

    n_params = sum(p.numel() for p in model.parameters())
    trial.set_user_attr("n_params", n_params)

    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        lr=lr,
        weight_decay=weight_decay,
        device=device
    )

    # Train
    best_val_loss = float('inf')
    for epoch in range(1, epochs + 1):
        trainer.train_epoch(epoch)
        val_loss = trainer.evaluate()

        if val_loss < best_val_loss:
            best_val_loss = val_loss

        # Report intermediate value
        trial.report(val_loss, epoch)

        # Handle pruning
        if trial.should_prune():
            raise optuna.TrialPruned()

    return best_val_loss


def main():
    # Settings
    n_trials = int(os.environ.get("OPTUNA_TRIALS", "20"))
    epochs_per_trial = int(os.environ.get("EPOCHS_PER_TRIAL", "3"))

    # Device
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 60)
    print("GPT Hyperparameter Optimization with Optuna")
    print("=" * 60)
    print(f"Device: {device}")
    print(f"Trials: {n_trials}")
    print(f"Epochs per trial: {epochs_per_trial}")
    print()

    # Load data
    print("Loading Shakespeare dataset...")
    train_text, val_text = load_shakespeare("data")

    # Create tokenizer
    tokenizer = CharacterTokenizer()
    tokenizer.fit(train_text + val_text)
    print(f"Vocabulary size: {tokenizer.vocab_size}")

    # Initial dataloaders (will be recreated per trial)
    train_loader, val_loader = create_dataloaders(
        train_text,
        val_text,
        tokenizer,
        block_size=128,
        batch_size=64
    )

    # Create study
    sampler = TPESampler(seed=42)
    study = optuna.create_study(
        direction="minimize",
        sampler=sampler,
        pruner=optuna.pruners.MedianPruner(n_warmup_steps=1)
    )

    # Optimize
    print()
    print("=" * 60)
    print("Starting Optimization")
    print("=" * 60)

    def objective_wrapper(trial):
        return objective(trial, train_loader, val_loader, tokenizer, device, epochs_per_trial)

    study.optimize(
        objective_wrapper,
        n_trials=n_trials,
        show_progress_bar=True,
        catch=(RuntimeError,)  # Catch OOM errors
    )

    # Results
    print()
    print("=" * 60)
    print("Optimization Results")
    print("=" * 60)

    print(f"\nBest trial: #{study.best_trial.number}")
    print(f"Best validation loss: {study.best_value:.4f}")
    print(f"Best perplexity: {math.exp(study.best_value):.2f}")
    print("\nBest hyperparameters:")
    for key, value in study.best_params.items():
        print(f"  {key}: {value}")

    # Train final model with best params
    print()
    print("=" * 60)
    print("Training Final Model with Best Parameters")
    print("=" * 60)

    best = study.best_params
    block_size = best.get("block_size", 128)
    batch_size = best.get("batch_size", 64)

    train_loader, val_loader = create_dataloaders(
        train_text, val_text, tokenizer,
        block_size=block_size,
        batch_size=batch_size
    )

    d_model = best["d_model"]
    n_heads = best["n_heads"]
    if d_model % n_heads != 0:
        n_heads = [h for h in [4, 6, 8] if d_model % h == 0][0]

    final_model = GPTLanguageModel(
        vocab_size=tokenizer.vocab_size,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=best["n_layers"],
        dropout=best["dropout"]
    )

    trainer = Trainer(
        model=final_model,
        train_loader=train_loader,
        val_loader=val_loader,
        lr=best["lr"],
        weight_decay=best["weight_decay"],
        device=device
    )

    # Full training
    history = trainer.train(
        epochs=10,
        eval_interval=1,
        save_path="models/optimized_model.pt"
    )

    final_val_loss = history['val_loss'][-1]
    final_perplexity = history['perplexity'][-1]

    print()
    print("=" * 60)
    print("Final Results")
    print("=" * 60)
    print(f"Final Validation Loss: {final_val_loss:.4f}")
    print(f"Final Perplexity: {final_perplexity:.2f}")

    # Generate samples
    print()
    print("Sample generation:")
    sample = trainer.generate_sample(tokenizer, "ROMEO:", max_tokens=200, temperature=0.8)
    print(sample[:500])

    # Save results
    os.makedirs("models", exist_ok=True)
    tokenizer.save("models/tokenizer.json")

    results = {
        "timestamp": datetime.now().isoformat(),
        "device": device,
        "n_trials": n_trials,
        "epochs_per_trial": epochs_per_trial,
        "best_trial": study.best_trial.number,
        "best_params": study.best_params,
        "best_val_loss": study.best_value,
        "best_perplexity": math.exp(study.best_value),
        "final_val_loss": final_val_loss,
        "final_perplexity": final_perplexity,
        "history": history
    }

    with open("models/optimization_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print()
    print("=" * 60)
    print("Results saved to models/optimization_results.json")
    print("Model saved to models/optimized_model.pt")
    print("=" * 60)


if __name__ == "__main__":
    main()
