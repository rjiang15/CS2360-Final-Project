#!/usr/bin/env python3
"""
Scaling experiments for hallucination detector using Transformer architecture.

Trains Transformer models from 10M to 200M parameters, scaling both model dimension
and depth with emphasis on depth.

Usage:
    # Run all scaling experiments
    python train_scaling_transformer.py \
        --data_dir output/newgen1000/Llama-3.1-8B-Instruct/training_data_balanced

    # Run specific scales only
    python train_scaling_transformer.py \
        --data_dir output/newgen1000/Llama-3.1-8B-Instruct/training_data_balanced \
        --scales 10M 50M 100M

    # Quick test with fewer epochs
    python train_scaling_transformer.py \
        --data_dir output/newgen1000/Llama-3.1-8B-Instruct/training_data_balanced \
        --scales 10M 20M \
        --epochs 5
"""

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, roc_auc_score, confusion_matrix
)
from tqdm import tqdm
import seaborn as sns

# Set random seeds
torch.manual_seed(42)
np.random.seed(42)


# =============================================================================
# Model Configurations for Scaling
# =============================================================================

def calculate_transformer_params(
    input_dim: int,
    d_model: int,
    nhead: int,
    num_layers: int,
    dim_feedforward: int,
    output_dim: int = 2
) -> int:
    """Calculate total parameters for a Transformer encoder."""
    params = 0

    # Input projection: input_dim -> d_model
    params += input_dim * d_model + d_model

    # Positional encoding (if learned): seq_len * d_model
    # We'll use sinusoidal, so no params

    # Per transformer layer:
    # - Multi-head attention: 4 * d_model^2 + 4 * d_model (Q, K, V, O projections + biases)
    # - Layer norm 1: 2 * d_model
    # - FFN: d_model * dim_ff + dim_ff + dim_ff * d_model + d_model
    # - Layer norm 2: 2 * d_model
    per_layer = (
        4 * d_model * d_model + 4 * d_model +  # attention
        2 * d_model +  # layer norm 1
        d_model * dim_feedforward + dim_feedforward +  # FFN layer 1
        dim_feedforward * d_model + d_model +  # FFN layer 2
        2 * d_model  # layer norm 2
    )
    params += num_layers * per_layer

    # Output classifier: d_model -> output_dim
    params += d_model * output_dim + output_dim

    return params


# Define scaling configurations (depth-focused)
# Format: {name: (d_model, num_layers, nhead)}
# Width scales from 256 to 512, with heavy emphasis on depth
# The nhead scaling is somewhat residual, never actually applied so left as 8 for all
SCALING_CONFIGS = {
    '10M': (256, 12, 8),     # ~9.6M params
    '20M': (288, 19, 8),     # ~19.8M params
    '30M': (320, 23, 8),     # ~30.4M params
    '40M': (352, 26, 8),     # ~40.8M params
    '50M': (384, 27, 8),     # ~50.0M params
    '60M': (384, 33, 8),     # ~60.6M params
    '70M': (416, 33, 8),     # ~71.2M params
    '80M': (416, 38, 8),     # ~81.8M params
    '90M': (448, 37, 8),     # ~91.2M params
    '100M': (448, 41, 8),    # ~101.0M params
    '200M': (512, 62, 8),    # ~198.4M params
}


def get_scaling_configs() -> Dict[str, Tuple[int, int, int, int]]:
    """Get all scaling configurations with actual parameter counts."""
    configs = {}
    input_dim = 20  # Top-20 logprobs

    for name, (d_model, num_layers, nhead) in SCALING_CONFIGS.items():
        dim_feedforward = 4 * d_model  # Standard transformer ratio
        params = calculate_transformer_params(
            input_dim, d_model, nhead, num_layers, dim_feedforward
        )
        configs[name] = (d_model, num_layers, nhead, params)

    return configs


# =============================================================================
# Dataset
# =============================================================================

class HallucinationDataset(Dataset):
    """Dataset for hallucination detection using top-20 logprobs."""

    def __init__(self, data_dir, max_tokens=256):
        self.data_dir = Path(data_dir)
        self.max_tokens = max_tokens

        # Load metadata
        self.metadata = pd.read_csv(self.data_dir / 'metadata.csv')

        # Binary classification
        if 'binary_label' not in self.metadata.columns:
            self.metadata['binary_label'] = (self.metadata['label'] == 1).astype(int)

        print(f"Loaded {len(self.metadata)} samples")
        print(f"  Hallucinated: {self.metadata['binary_label'].sum()}")
        print(f"  Not hallucinated: {(1 - self.metadata['binary_label']).sum()}")

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, idx):
        row = self.metadata.iloc[idx]

        # Load logprobs from npz file
        npz_path = self.data_dir / row['logprobs_file']
        data = np.load(npz_path)

        token_ids = data['token_ids']
        num_tokens = len(token_ids)

        # Top-20 logprobs: shape (num_tokens, 20)
        top20_logprobs = data['top20_logprobs']

        # Pad to max_tokens
        if num_tokens < self.max_tokens:
            padding = np.zeros((self.max_tokens - num_tokens, 20), dtype=np.float32)
            top20_logprobs = np.vstack([top20_logprobs, padding])
        else:
            top20_logprobs = top20_logprobs[:self.max_tokens]

        # Attention mask
        attention_mask = np.zeros(self.max_tokens, dtype=np.float32)
        attention_mask[:min(num_tokens, self.max_tokens)] = 1.0

        return {
            'logprobs': torch.from_numpy(top20_logprobs),
            'attention_mask': torch.from_numpy(attention_mask),
            'label': torch.tensor(int(row['binary_label']), dtype=torch.long),
            'num_tokens': torch.tensor(min(num_tokens, self.max_tokens), dtype=torch.long),
        }


# =============================================================================
# Transformer Model
# =============================================================================

class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding."""

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        # Create positional encoding matrix
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))

        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        # Register as buffer (not a parameter)
        self.register_buffer('pe', pe)

    def forward(self, x):
        """
        Args:
            x: (batch, seq_len, d_model)
        """
        x = x + self.pe[:x.size(1)]
        return self.dropout(x)


class TransformerHallucinationDetector(nn.Module):
    """
    Transformer-based hallucination detector.

    Architecture:
    1. Input projection: (batch, seq_len, 20) -> (batch, seq_len, d_model)
    2. Positional encoding
    3. Transformer encoder layers
    4. Pooling (mean over sequence with attention mask)
    5. Classification head
    """

    def __init__(
        self,
        input_dim: int = 20,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 6,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
        max_seq_len: int = 256
    ):
        super().__init__()
        self.d_model = d_model

        # Input projection
        self.input_projection = nn.Linear(input_dim, d_model)

        # Positional encoding
        self.pos_encoder = PositionalEncoding(d_model, max_seq_len, dropout)

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True  # Pre-norm for better training stability
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False
        )

        # Classification head
        self.classifier = nn.Linear(d_model, 2)

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize weights with Xavier/Glorot."""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, logprobs, attention_mask):
        """
        Args:
            logprobs: (batch, seq_len, input_dim) - top-20 logprobs
            attention_mask: (batch, seq_len) - 1 for real tokens, 0 for padding

        Returns:
            logits: (batch, 2) - classification logits
        """
        # Input projection: (batch, seq_len, 20) -> (batch, seq_len, d_model)
        x = self.input_projection(logprobs)

        # Scale by sqrt(d_model) as in original transformer
        x = x * math.sqrt(self.d_model)

        # Add positional encoding
        x = self.pos_encoder(x)

        # Create attention mask for transformer (True = masked/ignored)
        # PyTorch transformer expects: True for positions to mask
        src_key_padding_mask = (attention_mask == 0)

        # Transformer encoder
        x = self.transformer_encoder(x, src_key_padding_mask=src_key_padding_mask)

        # Mean pooling over sequence (ignoring padding)
        # Expand mask for broadcasting: (batch, seq_len) -> (batch, seq_len, 1)
        mask_expanded = attention_mask.unsqueeze(-1)
        x_masked = x * mask_expanded
        x_sum = x_masked.sum(dim=1)  # (batch, d_model)
        mask_sum = mask_expanded.sum(dim=1).clamp(min=1)  # (batch, 1)
        x_pooled = x_sum / mask_sum  # (batch, d_model)

        # Classification
        logits = self.classifier(x_pooled)

        return logits


# =============================================================================
# Training Functions
# =============================================================================

def train_epoch(model, dataloader, criterion, optimizer, device, clip_grad=1.0):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    all_preds = []
    all_labels = []

    for batch in dataloader:
        logprobs = batch['logprobs'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['label'].to(device)

        optimizer.zero_grad()
        logits = model(logprobs, attention_mask)
        loss = criterion(logits, labels)

        loss.backward()

        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)

        optimizer.step()

        total_loss += loss.item()
        preds = logits.argmax(dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(dataloader)
    accuracy = accuracy_score(all_labels, all_preds)

    return avg_loss, accuracy


def evaluate(model, dataloader, criterion, device):
    """Evaluate model."""
    model.eval()
    total_loss = 0
    all_preds = []
    all_probs = []
    all_labels = []

    with torch.no_grad():
        for batch in dataloader:
            logprobs = batch['logprobs'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)

            logits = model(logprobs, attention_mask)
            loss = criterion(logits, labels)

            total_loss += loss.item()
            probs = F.softmax(logits, dim=1)
            preds = logits.argmax(dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(dataloader)

    metrics = {
        'loss': avg_loss,
        'accuracy': accuracy_score(all_labels, all_preds),
        'precision': precision_score(all_labels, all_preds, zero_division=0),
        'recall': recall_score(all_labels, all_preds, zero_division=0),
        'f1': f1_score(all_labels, all_preds, zero_division=0),
    }

    if len(np.unique(all_labels)) > 1:
        metrics['roc_auc'] = roc_auc_score(all_labels, all_probs)

    return metrics, all_preds, all_probs, all_labels


def train_model(
    model,
    train_loader,
    val_loader,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    device,
    warmup_epochs: int = 5,
    verbose: bool = True
) -> Dict:
    """Train a model and return history."""
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)

    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': [],
        'val_f1': [],
        'val_roc_auc': [],
    }

    best_f1 = 0
    best_state = None

    for epoch in range(epochs):
        # Learning rate warmup
        if epoch < warmup_epochs:
            warmup_factor = (epoch + 1) / warmup_epochs
            for param_group in optimizer.param_groups:
                param_group['lr'] = learning_rate * warmup_factor

        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_metrics, _, _, _ = evaluate(model, val_loader, criterion, device)

        # Only use scheduler after warmup
        if epoch >= warmup_epochs:
            scheduler.step(val_metrics['f1'])

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_metrics['loss'])
        history['val_acc'].append(val_metrics['accuracy'])
        history['val_f1'].append(val_metrics['f1'])
        history['val_roc_auc'].append(val_metrics.get('roc_auc', 0))

        if val_metrics['f1'] > best_f1:
            best_f1 = val_metrics['f1']
            best_state = model.state_dict().copy()

        if verbose and (epoch + 1) % 5 == 0:
            print(f"  Epoch {epoch+1}/{epochs}: "
                  f"Train Loss={train_loss:.4f}, Val F1={val_metrics['f1']:.4f}")

    # Load best model
    if best_state is not None:
        model.load_state_dict(best_state)

    return history, best_f1


# =============================================================================
# Plotting Functions
# =============================================================================

def plot_confusion_matrix(labels, preds, save_path, title="Confusion Matrix"):
    """Plot and save confusion matrix heatmap."""
    cm = confusion_matrix(labels, preds)

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=['Not Hallucinated', 'Hallucinated'],
        yticklabels=['Not Hallucinated', 'Hallucinated']
    )
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_scaling_results(results: Dict, output_dir: Path):
    """Generate plots for scaling experiments."""

    # Extract data
    scales = list(results.keys())
    params = [results[s]['params'] for s in scales]
    f1_scores = [results[s]['avg_f1'] for s in scales]
    accuracies = [results[s]['avg_accuracy'] for s in scales]
    num_layers = [results[s]['num_layers'] for s in scales]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # F1 vs Parameters
    ax = axes[0, 0]
    ax.plot(params, f1_scores, 'bo-', linewidth=2, markersize=8)
    ax.set_xlabel('Number of Parameters')
    ax.set_ylabel('F1 Score')
    ax.set_title('F1 Score vs Model Size (Transformer)')
    ax.set_xscale('log')
    ax.grid(alpha=0.3)
    for i, scale in enumerate(scales):
        ax.annotate(scale, (params[i], f1_scores[i]),
                   textcoords="offset points", xytext=(5, 5), fontsize=8)

    # Accuracy vs Parameters
    ax = axes[0, 1]
    ax.plot(params, accuracies, 'go-', linewidth=2, markersize=8)
    ax.set_xlabel('Number of Parameters')
    ax.set_ylabel('Accuracy')
    ax.set_title('Accuracy vs Model Size (Transformer)')
    ax.set_xscale('log')
    ax.grid(alpha=0.3)

    # F1 vs Number of Layers
    ax = axes[1, 0]
    ax.plot(num_layers, f1_scores, 'ro-', linewidth=2, markersize=8)
    ax.set_xlabel('Number of Layers')
    ax.set_ylabel('F1 Score')
    ax.set_title('F1 Score vs Depth (Transformer)')
    ax.grid(alpha=0.3)
    for i, scale in enumerate(scales):
        ax.annotate(scale, (num_layers[i], f1_scores[i]),
                   textcoords="offset points", xytext=(5, 5), fontsize=8)

    # Parameters breakdown
    ax = axes[1, 1]
    d_models = [results[s]['d_model'] for s in scales]

    x = np.arange(len(scales))
    width = 0.35

    ax2 = ax.twinx()
    bars1 = ax.bar(x - width/2, num_layers, width, label='Layers', color='steelblue')
    bars2 = ax2.bar(x + width/2, d_models, width, label='d_model', color='coral')

    ax.set_xlabel('Scale')
    ax.set_ylabel('Number of Layers', color='steelblue')
    ax2.set_ylabel('Model Dimension', color='coral')
    ax.set_title('Transformer Architecture Scaling')
    ax.set_xticks(x)
    ax.set_xticklabels(scales, rotation=45)
    ax.tick_params(axis='y', labelcolor='steelblue')
    ax2.tick_params(axis='y', labelcolor='coral')

    # Combine legends
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc='upper left')

    plt.tight_layout()
    plot_path = output_dir / 'scaling_results_transformer.png'
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"Saved scaling plot to: {plot_path}")
    plt.close()


# =============================================================================
# Main Scaling Experiment
# =============================================================================

def run_scaling_experiments(
    data_dir: str,
    output_dir: str,
    scales: List[str],
    epochs: int = 30,
    batch_size: int = 32,
    learning_rate: float = 1e-4,  # Lower LR for transformers
    weight_decay: float = 1e-2,   # Higher weight decay for transformers
    val_split: float = 0.2,
    num_runs: int = 1
):
    """Run scaling experiments across different model sizes."""

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)

    # Load dataset
    print("\nLoading dataset...")
    dataset = HallucinationDataset(data_dir)

    # Split dataset
    val_size = int(len(dataset) * val_split)
    train_size = len(dataset) - val_size
    train_dataset, val_dataset = random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    # Get configurations
    configs = get_scaling_configs()

    # Filter to requested scales
    if scales:
        configs = {k: v for k, v in configs.items() if k in scales}

    print(f"\n{'='*70}")
    print("Transformer Scaling Experiment Configurations")
    print(f"{'='*70}")
    print(f"{'Scale':<10} {'d_model':<10} {'Layers':<10} {'Heads':<8} {'Parameters':<15}")
    print(f"{'-'*70}")
    for name, (d_model, num_layers, nhead, params) in configs.items():
        print(f"{name:<10} {d_model:<10} {num_layers:<10} {nhead:<8} {params:,}")
    print(f"{'='*70}\n")

    # Run experiments
    results = {}

    for scale_name, (d_model, num_layers, nhead, target_params) in configs.items():
        print(f"\n{'='*70}")
        print(f"Training {scale_name} Transformer ({target_params:,} parameters)")
        print(f"  d_model: {d_model}, Layers: {num_layers}, Heads: {nhead}")
        print(f"{'='*70}")

        run_results = []

        for run in range(num_runs):
            if num_runs > 1:
                print(f"\n  Run {run + 1}/{num_runs}")

            # Create model
            dim_feedforward = 4 * d_model
            model = TransformerHallucinationDetector(
                input_dim=20,
                d_model=d_model,
                nhead=nhead,
                num_layers=num_layers,
                dim_feedforward=dim_feedforward,
                dropout=0.1,
                max_seq_len=256
            ).to(device)

            # Verify parameter count
            actual_params = sum(p.numel() for p in model.parameters())
            print(f"  Actual parameters: {actual_params:,}")

            # Train
            start_time = time.time()
            history, best_f1 = train_model(
                model, train_loader, val_loader,
                epochs=epochs,
                learning_rate=learning_rate,
                weight_decay=weight_decay,
                device=device,
                warmup_epochs=5,
                verbose=True
            )
            train_time = time.time() - start_time

            # Final evaluation
            criterion = nn.CrossEntropyLoss()
            final_metrics, preds, probs, labels = evaluate(model, val_loader, criterion, device)

            run_result = {
                'best_f1': best_f1,
                'final_metrics': final_metrics,
                'train_time': train_time,
                'history': history,
            }
            run_results.append(run_result)

            print(f"\n  Results: F1={final_metrics['f1']:.4f}, "
                  f"Acc={final_metrics['accuracy']:.4f}, "
                  f"Time={train_time:.1f}s")

            # Save confusion matrix
            cm_path = output_dir / f'confusion_matrix_{scale_name}_run{run}.png'
            plot_confusion_matrix(
                labels, preds, cm_path,
                title=f'Confusion Matrix - {scale_name} Transformer ({actual_params:,} params)'
            )
            print(f"  Saved confusion matrix to: {cm_path}")

            # Save model
            model_path = output_dir / f'model_{scale_name}_run{run}.pt'
            torch.save({
                'model_state_dict': model.state_dict(),
                'config': {
                    'd_model': d_model,
                    'num_layers': num_layers,
                    'nhead': nhead,
                    'dim_feedforward': dim_feedforward,
                    'params': actual_params,
                },
                'metrics': final_metrics,
                'history': history,
            }, model_path)

        # Aggregate results
        if num_runs > 1:
            avg_f1 = np.mean([r['best_f1'] for r in run_results])
            std_f1 = np.std([r['best_f1'] for r in run_results])
            avg_acc = np.mean([r['final_metrics']['accuracy'] for r in run_results])
        else:
            avg_f1 = run_results[0]['best_f1']
            std_f1 = 0
            avg_acc = run_results[0]['final_metrics']['accuracy']

        results[scale_name] = {
            'd_model': d_model,
            'num_layers': num_layers,
            'nhead': nhead,
            'params': actual_params,
            'avg_f1': float(avg_f1),
            'std_f1': float(std_f1),
            'avg_accuracy': float(avg_acc),
            'runs': run_results,
        }

    # Save all results
    results_path = output_dir / 'scaling_results_transformer.json'

    # Convert to JSON-serializable format
    json_results = {}
    for k, v in results.items():
        json_results[k] = {
            'd_model': v['d_model'],
            'num_layers': v['num_layers'],
            'nhead': v['nhead'],
            'params': v['params'],
            'avg_f1': v['avg_f1'],
            'std_f1': v['std_f1'],
            'avg_accuracy': v['avg_accuracy'],
            'best_f1_per_run': [r['best_f1'] for r in v['runs']],
            'train_time_per_run': [r['train_time'] for r in v['runs']],
        }

    with open(results_path, 'w') as f:
        json.dump(json_results, f, indent=2)
    print(f"\nSaved results to: {results_path}")

    # Generate plots
    plot_scaling_results(results, output_dir)

    # Print summary
    print(f"\n{'='*70}")
    print("Transformer Scaling Experiment Summary")
    print(f"{'='*70}")
    print(f"{'Scale':<10} {'Params':<15} {'Layers':<8} {'F1':<10} {'Accuracy':<10}")
    print(f"{'-'*70}")
    for name in configs.keys():
        r = results[name]
        f1_str = f"{r['avg_f1']:.4f}"
        if r['std_f1'] > 0:
            f1_str += f" ± {r['std_f1']:.4f}"
        print(f"{name:<10} {r['params']:,}  {r['num_layers']:<8} {f1_str:<10} {r['avg_accuracy']:.4f}")
    print(f"{'='*70}\n")

    return results


def main():
    parser = argparse.ArgumentParser(
        description='Run Transformer scaling experiments for hallucination detector',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )

    parser.add_argument('--data_dir', type=str, required=True,
                       help='Path to training data directory')
    parser.add_argument('--output_dir', type=str, default='./scaling_experiments_transformer',
                       help='Output directory for results')
    parser.add_argument('--scales', type=str, nargs='*', default=None,
                       help='Specific scales to run (e.g., 10M 50M 100M). '
                            'Default: all scales')
    parser.add_argument('--epochs', type=int, default=30,
                       help='Number of training epochs per model')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size')
    parser.add_argument('--learning_rate', type=float, default=1e-4,
                       help='Learning rate (default: 1e-4 for transformers)')
    parser.add_argument('--weight_decay', type=float, default=1e-2,
                       help='Weight decay (default: 1e-2 for transformers)')
    parser.add_argument('--val_split', type=float, default=0.2,
                       help='Validation split ratio')
    parser.add_argument('--num_runs', type=int, default=1,
                       help='Number of runs per scale (for variance estimation)')

    args = parser.parse_args()

    # Validate scales
    valid_scales = list(SCALING_CONFIGS.keys())
    if args.scales:
        for s in args.scales:
            if s not in valid_scales:
                print(f"Error: Invalid scale '{s}'. Valid scales: {valid_scales}")
                return 1

    print(f"{'='*70}")
    print("Hallucination Detector Transformer Scaling Experiments")
    print(f"{'='*70}")
    print(f"Data directory: {args.data_dir}")
    print(f"Output directory: {args.output_dir}")
    print(f"Scales: {args.scales if args.scales else 'all'}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.learning_rate}")
    print(f"{'='*70}\n")

    run_scaling_experiments(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        scales=args.scales,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        val_split=args.val_split,
        num_runs=args.num_runs
    )

    return 0


if __name__ == '__main__':
    exit(main())
