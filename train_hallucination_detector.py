#!/usr/bin/env python3
"""
Train a hallucination detector using top-20 logprobs.

This script trains an MLP to predict whether a model hallucinated based on
the logprob distributions during generation.

Usage:
    # Basic training
    python train_hallucination_detector.py \
        --data_dir output/precise_wikiqa_goodwiki_dynamic/Llama-3.1-8B-Instruct/training_data_top20

    # With custom hyperparameters
    python train_hallucination_detector.py \
        --data_dir output/precise_wikiqa_goodwiki_dynamic/Llama-3.1-8B-Instruct/training_data_top20 \
        --hidden_dim 256 \
        --num_layers 3 \
        --batch_size 16 \
        --learning_rate 1e-3 \
        --epochs 50

    # Use LSTM instead of pooling
    python train_hallucination_detector.py \
        --data_dir output/precise_wikiqa_goodwiki_dynamic/Llama-3.1-8B-Instruct/training_data_top20 \
        --model_type lstm
"""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
from torch.optim import Adam, AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingLR

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)
from tqdm import tqdm

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)


class HallucinationDataset(Dataset):
    """Dataset for hallucination detection using top-20 logprobs."""

    def __init__(self, data_dir, max_tokens=256, use_top20=True):
        self.data_dir = Path(data_dir)
        self.max_tokens = max_tokens
        self.use_top20 = use_top20

        # Load metadata
        self.metadata = pd.read_csv(self.data_dir / 'metadata.csv')

        # Binary classification: hallucinated (1) vs not hallucinated (0)
        # Combine correct (label=0) and abstained (label=2) as "not hallucinated"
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

        if self.use_top20:
            # Top-20 logprobs: shape (num_tokens, 20)
            top20_logprobs = data['top20_logprobs']

            # Pad to max_tokens
            if num_tokens < self.max_tokens:
                padding = np.zeros((self.max_tokens - num_tokens, 20), dtype=np.float32)
                top20_logprobs = np.vstack([top20_logprobs, padding])
            else:
                top20_logprobs = top20_logprobs[:self.max_tokens]

            logprobs = top20_logprobs
        else:
            # Full vocabulary logprobs
            logprobs = data['logprobs']
            if num_tokens < self.max_tokens:
                padding = np.zeros((self.max_tokens - num_tokens, logprobs.shape[1]), dtype=np.float32)
                logprobs = np.vstack([logprobs, padding])
            else:
                logprobs = logprobs[:self.max_tokens]

        # Create attention mask (1 for real tokens, 0 for padding)
        attention_mask = np.zeros(self.max_tokens, dtype=np.float32)
        attention_mask[:min(num_tokens, self.max_tokens)] = 1.0

        return {
            'logprobs': torch.from_numpy(logprobs),
            'attention_mask': torch.from_numpy(attention_mask),
            'label': torch.tensor(int(row['binary_label']), dtype=torch.long),
            'num_tokens': torch.tensor(min(num_tokens, self.max_tokens), dtype=torch.long),
            'index': torch.tensor(int(row['index']), dtype=torch.long),
        }


class MLPHallucinationDetector(nn.Module):
    """
    Simple MLP baseline for hallucination detection.

    Architecture (Baseline):
    1. Input: (batch, seq_len, input_dim) - top-20 logprobs per token
    2. Flatten: (batch, seq_len * input_dim)
    3. MLP: Simple feed-forward layers (Linear → ReLU → Dropout)
    4. Output: (batch, 2) - logits for [not_hallucinated, hallucinated]

    This is a BASELINE model using only basic components:
    - Linear layers
    - ReLU activation
    - Dropout regularization

    No complex operations (no LSTM, no attention, no pooling tricks).
    """

    def __init__(
        self,
        seq_len=256,
        input_dim=20,
        hidden_dim=1200,
        num_layers=3,
        dropout=0.3
    ):
        super().__init__()
        self.seq_len = seq_len
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        # Flattened input size
        flattened_dim = seq_len * input_dim  # 256 * 20 = 5,120

        # Build simple MLP
        layers = []

        # First layer: flattened input → hidden
        layers.append(nn.Linear(flattened_dim, hidden_dim))
        layers.append(nn.ReLU())
        layers.append(nn.Dropout(dropout))

        # Hidden layers: hidden → hidden
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))

        self.mlp = nn.Sequential(*layers)

        # Output layer: hidden → 2 classes
        self.output = nn.Linear(hidden_dim, 2)

    def forward(self, logprobs, attention_mask):
        """
        Args:
            logprobs: (batch, seq_len, input_dim) - e.g., (32, 256, 20)
            attention_mask: (batch, seq_len) - not used in baseline, but kept for API compatibility

        Returns:
            logits: (batch, 2) - classification logits
        """
        batch_size = logprobs.size(0)

        # Flatten sequence and features: (batch, seq_len, input_dim) → (batch, seq_len * input_dim)
        flat = logprobs.view(batch_size, -1)  # (batch, 5120)

        # Apply MLP
        hidden = self.mlp(flat)  # (batch, hidden_dim)

        # Output classification logits
        logits = self.output(hidden)  # (batch, 2)

        return logits


class LSTMHallucinationDetector(nn.Module):
    """LSTM-based hallucination detector."""

    def __init__(
        self,
        input_dim=20,
        hidden_dim=128,
        num_layers=2,
        dropout=0.3,
        bidirectional=True
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.bidirectional = bidirectional

        # LSTM
        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional,
            batch_first=True
        )

        # Output layer
        lstm_output_dim = hidden_dim * 2 if bidirectional else hidden_dim
        self.output = nn.Linear(lstm_output_dim, 2)

    def forward(self, logprobs, attention_mask):
        """
        Args:
            logprobs: (batch, seq_len, input_dim)
            attention_mask: (batch, seq_len)

        Returns:
            logits: (batch, 2)
        """
        # LSTM
        lstm_out, (hidden, cell) = self.lstm(logprobs)

        # Use last hidden state
        if self.bidirectional:
            # Concatenate forward and backward hidden states
            hidden = torch.cat([hidden[-2], hidden[-1]], dim=1)
        else:
            hidden = hidden[-1]

        # Output
        logits = self.output(hidden)

        return logits


def compute_class_weights(dataset):
    """Compute class weights for imbalanced dataset."""
    labels = [dataset[i]['label'].item() for i in range(len(dataset))]
    unique, counts = np.unique(labels, return_counts=True)

    # Inverse frequency weighting
    weights = len(labels) / (len(unique) * counts)

    return torch.FloatTensor(weights)


def train_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    all_preds = []
    all_labels = []

    pbar = tqdm(dataloader, desc="Training")
    for batch in pbar:
        logprobs = batch['logprobs'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['label'].to(device)

        # Forward pass
        optimizer.zero_grad()
        logits = model(logprobs, attention_mask)
        loss = criterion(logits, labels)

        # Backward pass
        loss.backward()
        optimizer.step()

        # Track metrics
        total_loss += loss.item()
        preds = logits.argmax(dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

        pbar.set_postfix({'loss': loss.item()})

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
        for batch in tqdm(dataloader, desc="Evaluating"):
            logprobs = batch['logprobs'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)

            # Forward pass
            logits = model(logprobs, attention_mask)
            loss = criterion(logits, labels)

            # Track metrics
            total_loss += loss.item()
            probs = F.softmax(logits, dim=1)
            preds = logits.argmax(dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())  # Probability of hallucination
            all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(dataloader)

    # Compute metrics
    metrics = {
        'loss': avg_loss,
        'accuracy': accuracy_score(all_labels, all_preds),
        'precision': precision_score(all_labels, all_preds, zero_division=0),
        'recall': recall_score(all_labels, all_preds, zero_division=0),
        'f1': f1_score(all_labels, all_preds, zero_division=0),
    }

    # ROC AUC
    if len(np.unique(all_labels)) > 1:
        metrics['roc_auc'] = roc_auc_score(all_labels, all_probs)

    return metrics, all_preds, all_probs, all_labels


def plot_training_history(history, save_path):
    """Plot training history."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # Loss
    axes[0, 0].plot(history['train_loss'], label='Train')
    axes[0, 0].plot(history['val_loss'], label='Validation')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Training Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)

    # Accuracy
    axes[0, 1].plot(history['train_acc'], label='Train')
    axes[0, 1].plot(history['val_acc'], label='Validation')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].set_title('Accuracy')
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)

    # F1 Score
    axes[1, 0].plot(history['val_f1'], label='Validation F1', color='green')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('F1 Score')
    axes[1, 0].set_title('F1 Score')
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.3)

    # Learning Rate (if tracked)
    if 'lr' in history:
        axes[1, 1].plot(history['lr'], color='orange')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Learning Rate')
        axes[1, 1].set_title('Learning Rate Schedule')
        axes[1, 1].set_yscale('log')
        axes[1, 1].grid(alpha=0.3)
    else:
        axes[1, 1].axis('off')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Saved training history plot to: {save_path}")


def plot_confusion_matrix(labels, preds, save_path):
    """Plot confusion matrix."""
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
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Saved confusion matrix to: {save_path}")


def plot_roc_curve(labels, probs, save_path):
    """Plot ROC curve."""
    fpr, tpr, thresholds = roc_curve(labels, probs)
    auc = roc_auc_score(labels, probs)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, linewidth=2, label=f'ROC (AUC = {auc:.3f})')
    plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Saved ROC curve to: {save_path}")


def main():
    parser = argparse.ArgumentParser(description='Train hallucination detector')

    # Data
    parser.add_argument('--data_dir', type=str, required=True,
                       help='Path to training_data_top20 directory')
    parser.add_argument('--val_split', type=float, default=0.2,
                       help='Validation split ratio (default: 0.2)')

    # Model
    parser.add_argument('--hidden_dim', type=int, default=1200,
                       help='Hidden dimension (default: 1200 for ~10M params)')
    parser.add_argument('--num_layers', type=int, default=3,
                       help='Number of MLP layers (default: 3)')
    parser.add_argument('--dropout', type=float, default=0.3,
                       help='Dropout rate (default: 0.3)')

    # Training
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size (default: 32)')
    parser.add_argument('--epochs', type=int, default=30,
                       help='Number of epochs (default: 30)')
    parser.add_argument('--learning_rate', type=float, default=1e-3,
                       help='Learning rate (default: 1e-3)')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                       help='Weight decay (default: 1e-4)')
    parser.add_argument('--use_class_weights', action='store_true',
                       help='Use class weights for imbalanced data')
    parser.add_argument('--scheduler', type=str, default='plateau',
                       choices=['plateau', 'cosine', 'none'],
                       help='Learning rate scheduler (default: plateau)')

    # Output
    parser.add_argument('--output_dir', type=str, default='./hallucination_detector',
                       help='Output directory for model and plots')
    parser.add_argument('--save_best', action='store_true', default=True,
                       help='Save best model based on validation F1')

    args = parser.parse_args()

    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)

    # Load dataset
    print("\nLoading dataset...")
    dataset = HallucinationDataset(args.data_dir)

    # Train/val split
    val_size = int(len(dataset) * args.val_split)
    train_size = len(dataset) - val_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    print(f"\nDataset split:")
    print(f"  Training:   {len(train_dataset)} samples")
    print(f"  Validation: {len(val_dataset)} samples")

    # Data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0
    )

    # Create model
    print(f"\nCreating baseline MLP model...")
    model = MLPHallucinationDetector(
        seq_len=256,
        input_dim=20,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout
    )
    model = model.to(device)

    # Count parameters
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {num_params:,}")

    # Loss function
    if args.use_class_weights:
        class_weights = compute_class_weights(dataset)
        class_weights = class_weights.to(device)
        print(f"Using class weights: {class_weights.cpu().numpy()}")
        criterion = nn.CrossEntropyLoss(weight=class_weights)
    else:
        criterion = nn.CrossEntropyLoss()

    # Optimizer
    optimizer = AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay
    )

    # Scheduler
    if args.scheduler == 'plateau':
        scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)
    elif args.scheduler == 'cosine':
        scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    else:
        scheduler = None

    # Training loop
    print(f"\nTraining for {args.epochs} epochs...")
    print("="*60)

    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': [],
        'val_f1': [],
        'lr': []
    }

    best_f1 = 0
    best_epoch = 0

    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch + 1}/{args.epochs}")
        print("-" * 60)

        # Train
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)

        # Validate
        val_metrics, val_preds, val_probs, val_labels = evaluate(model, val_loader, criterion, device)

        # Update scheduler
        if scheduler is not None:
            if args.scheduler == 'plateau':
                scheduler.step(val_metrics['f1'])
            else:
                scheduler.step()

        # Track history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_metrics['loss'])
        history['val_acc'].append(val_metrics['accuracy'])
        history['val_f1'].append(val_metrics['f1'])
        history['lr'].append(optimizer.param_groups[0]['lr'])

        # Print metrics
        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        print(f"Val Loss: {val_metrics['loss']:.4f} | Val Acc: {val_metrics['accuracy']:.4f}")
        print(f"Val Precision: {val_metrics['precision']:.4f} | Val Recall: {val_metrics['recall']:.4f}")
        print(f"Val F1: {val_metrics['f1']:.4f}", end='')
        if 'roc_auc' in val_metrics:
            print(f" | Val ROC-AUC: {val_metrics['roc_auc']:.4f}")
        else:
            print()

        # Save best model
        if args.save_best and val_metrics['f1'] > best_f1:
            best_f1 = val_metrics['f1']
            best_epoch = epoch + 1

            checkpoint = {
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_f1': best_f1,
                'args': vars(args)
            }
            torch.save(checkpoint, output_dir / 'best_model.pt')
            print(f"✓ Saved new best model (F1: {best_f1:.4f})")

    print("\n" + "="*60)
    print("Training complete!")
    print(f"Best validation F1: {best_f1:.4f} (epoch {best_epoch})")

    # Load best model for final evaluation
    if args.save_best:
        print("\nLoading best model for final evaluation...")
        checkpoint = torch.load(output_dir / 'best_model.pt')
        model.load_state_dict(checkpoint['model_state_dict'])

    # Final evaluation
    print("\nFinal evaluation on validation set:")
    val_metrics, val_preds, val_probs, val_labels = evaluate(model, val_loader, criterion, device)

    print(f"  Accuracy:  {val_metrics['accuracy']:.4f}")
    print(f"  Precision: {val_metrics['precision']:.4f}")
    print(f"  Recall:    {val_metrics['recall']:.4f}")
    print(f"  F1 Score:  {val_metrics['f1']:.4f}")
    if 'roc_auc' in val_metrics:
        print(f"  ROC-AUC:   {val_metrics['roc_auc']:.4f}")

    # Classification report
    print("\nClassification Report:")
    print(classification_report(
        val_labels,
        val_preds,
        target_names=['Not Hallucinated', 'Hallucinated'],
        digits=4
    ))

    # Save results
    results = {
        'args': vars(args),
        'best_epoch': best_epoch,
        'best_val_f1': float(best_f1),
        'final_metrics': {k: float(v) for k, v in val_metrics.items()},
        'history': {k: [float(x) for x in v] for k, v in history.items()}
    }

    with open(output_dir / 'results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved results to: {output_dir / 'results.json'}")

    # Plot training history
    plot_training_history(history, output_dir / 'training_history.png')

    # Plot confusion matrix
    plot_confusion_matrix(val_labels, val_preds, output_dir / 'confusion_matrix.png')

    # Plot ROC curve
    if 'roc_auc' in val_metrics:
        plot_roc_curve(val_labels, val_probs, output_dir / 'roc_curve.png')

    print(f"\n{'='*60}")
    print(f"All outputs saved to: {output_dir}")
    print(f"{'='*60}\n")


if __name__ == '__main__':
    main()
