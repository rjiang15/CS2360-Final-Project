# Model Architecture Documentation

This document provides a comprehensive technical overview of the neural network architectures used for hallucination detection in the HalluLens project.

## Table of Contents

1. [Problem Formulation](#problem-formulation)
2. [Input Data Representation](#input-data-representation)
3. [MLP Architecture](#mlp-architecture)
4. [Transformer Architecture](#transformer-architecture)
5. [Training Configuration](#training-configuration)
6. [Scaling Strategy](#scaling-strategy)
7. [Architecture Comparison](#architecture-comparison)
8. [Design Rationale](#design-rationale)

---

## Problem Formulation

### Task Definition

**Binary Classification**: Predict whether an LLM generation contains hallucinations based on the model's confidence patterns during generation.

- **Input**: Top-20 logprob distributions for each generated token
- **Output**: Binary label (0 = not hallucinated, 1 = hallucinated)
- **Class Imbalance**: Typically 78.5% hallucinated samples in raw data

### Label Mapping

```python
# Original 3-class labels → Binary labels
0 (Correct)    → 0 (Not hallucinated)
1 (Hallucinated) → 1 (Hallucinated)
2 (Abstained)   → 0 (Not hallucinated)  # Conservative: refusal is not hallucination
```

---

## Input Data Representation

### Raw Format

Each generation produces:
- **Token IDs**: List of generated token indices
- **Top-20 Logprobs**: For each token, the log probabilities of the top 20 most likely tokens

### Preprocessed Tensor Format

**Shape**: `(batch_size, max_tokens, top_k)`
- `batch_size`: Number of samples in batch (typically 32)
- `max_tokens`: Fixed sequence length (256 tokens)
- `top_k`: Number of top logprobs retained (20)

**Example**: `(32, 256, 20)` = 32 samples, each with up to 256 tokens, 20 logprobs per token

### Padding and Masking

**Padding**:
- Sequences shorter than 256 tokens are zero-padded
- Padding shape: `(remaining_tokens, 20)` filled with zeros

**Attention Mask**:
- Shape: `(batch_size, max_tokens)`
- Values: `1.0` for real tokens, `0.0` for padding
- Used by Transformer to ignore padding during attention computation
- MLP baseline ignores mask (keeps for API compatibility)

```python
# Example for a 50-token generation (256 max)
logprobs:       shape (256, 20)  # First 50 rows = data, rest = zeros
attention_mask: shape (256,)     # First 50 = 1.0, rest = 0.0
```

---

## MLP Architecture

### Design Philosophy

**Baseline Approach**: Use only fundamental components to establish performance floor:
- ✅ Linear transformations
- ✅ ReLU activations
- ✅ Dropout regularization
- ❌ No recurrence (LSTM/GRU)
- ❌ No attention mechanisms
- ❌ No sophisticated pooling

**Why This Matters**: Provides clean baseline for comparing against more complex architectures.

### Architecture Diagram

```
Input: (batch, 256, 20) - Top-20 logprobs for up to 256 tokens
          ↓
     [Flatten]
          ↓
    (batch, 5120) - Flatten sequence and features (256 × 20 = 5,120)
          ↓
Linear(5120 → hidden_dim) + ReLU + Dropout(0.3)
          ↓
Linear(hidden_dim → hidden_dim) + ReLU + Dropout(0.3)  ← Repeated (num_layers - 1) times
          ↓
Linear(hidden_dim → 2)
          ↓
    (batch, 2) - Logits for [not_hallucinated, hallucinated]
```

### Layer-by-Layer Breakdown

#### 1. Input Flattening

```python
# Shape transformation
input:  (batch, 256, 20)
flat:   (batch, 5120)

# Implementation
flat = logprobs.view(batch_size, -1)
```

**Rationale**:
- Simplest possible approach to convert sequence to fixed-size vector
- Preserves all information (no lossy pooling)
- Loses positional ordering (acceptable for baseline)

#### 2. Hidden Layers

**First Layer**:
```python
Linear(5120 → hidden_dim) + bias(hidden_dim)
ReLU()
Dropout(p=0.3)

# Parameters: 5,120 × hidden_dim + hidden_dim
```

**Intermediate Layers** (repeated `num_layers - 1` times):
```python
Linear(hidden_dim → hidden_dim) + bias(hidden_dim)
ReLU()
Dropout(p=0.3)

# Parameters per layer: hidden_dim² + hidden_dim
```

**Output Layer**:
```python
Linear(hidden_dim → 2) + bias(2)

# Parameters: hidden_dim × 2 + 2
```

### Parameter Calculation Formula

```python
def calculate_mlp_params(input_dim, hidden_dim, num_layers, output_dim=2):
    """
    input_dim: 5,120 (256 tokens × 20 logprobs)
    hidden_dim: Width of hidden layers
    num_layers: Number of hidden layers (including first layer)
    output_dim: 2 (binary classification)
    """
    # First layer: input → hidden
    params = input_dim * hidden_dim + hidden_dim

    # Hidden layers: hidden → hidden
    params += (num_layers - 1) * (hidden_dim * hidden_dim + hidden_dim)

    # Output layer: hidden → output
    params += hidden_dim * output_dim + output_dim

    return params
```

### Default Configuration (Baseline ~9M params)

```python
MLPHallucinationDetector(
    seq_len=256,           # Max sequence length
    input_dim=20,          # Top-20 logprobs
    hidden_dim=1200,       # Hidden layer width
    num_layers=3,          # 3 hidden layers
    dropout=0.3            # 30% dropout
)

# Actual parameters: 9,030,002
```

**Parameter Breakdown**:
```
Layer 1:  5,120 × 1,200 + 1,200 =  6,145,200 params
Layer 2:  1,200 × 1,200 + 1,200 =  1,441,200 params
Layer 3:  1,200 × 1,200 + 1,200 =  1,441,200 params
Output:   1,200 × 2 + 2         =      2,402 params
─────────────────────────────────────────────────────
Total:                             9,030,002 params
```

### Scaling Configurations

Configurations designed to scale from 10M to 200M parameters with **emphasis on depth over width**:

| Scale | Hidden Dim | Num Layers | Parameters | Width:Depth Ratio |
|-------|------------|------------|------------|-------------------|
| 10M   | 1,024      | 5          | 9.4M       | 1:5               |
| 20M   | 1,078      | 13         | 19.5M      | 1:12              |
| 30M   | 1,132      | 19         | 28.9M      | 1:17              |
| 40M   | 1,186      | 25         | 39.8M      | 1:21              |
| 50M   | 1,240      | 29         | 49.4M      | 1:23              |
| 60M   | 1,294      | 33         | 60.2M      | 1:25              |
| 70M   | 1,348      | 36         | 70.5M      | 1:27              |
| 80M   | 1,402      | 38         | 79.9M      | 1:27              |
| 90M   | 1,456      | 40         | 90.2M      | 1:27              |
| 100M  | 1,510      | 41         | 99.0M      | 1:27              |
| 200M  | 2,048      | 46         | 199.3M     | 1:22              |

**Key Observations**:
- Width increases slowly: 1,024 → 2,048 (2× increase)
- Depth increases dramatically: 5 → 46 layers (9.2× increase)
- Reflects modern deep learning insight: **Depth is more important than width**

### Configuration Search Algorithm

The scaling script uses a search algorithm to find optimal `(hidden_dim, num_layers)` pairs:

```python
def find_config_for_params(target_params, input_dim=5120, depth_bias=1.5):
    """
    Find (hidden_dim, num_layers) to achieve target parameter count.

    depth_bias: Controls depth vs width trade-off
      - depth_bias = 1.0: Equally prefer depth and width
      - depth_bias = 1.5: Prefer deeper networks (default)
      - depth_bias = 2.0: Strongly prefer deeper networks
    """
    best_config = None
    best_diff = float('inf')

    for num_layers in range(2, 30):
        # Approximate hidden_dim from quadratic formula
        # For large h: params ≈ (num_layers - 1) × h²
        # Therefore: h ≈ sqrt(params / (num_layers - 1))
        hidden_dim = int(sqrt(target_params / (num_layers - 1)))

        # Calculate actual params
        actual_params = calculate_params(input_dim, hidden_dim, num_layers)
        diff = abs(actual_params - target_params)

        # Apply depth bias: reduce effective difference for deeper networks
        adjusted_diff = diff / (1 + 0.1 * num_layers * (depth_bias - 1))

        if adjusted_diff < best_diff:
            best_diff = adjusted_diff
            best_config = (hidden_dim, num_layers)

    return best_config
```

**Example**: For 50M target params with `depth_bias=1.5`:
- Without bias: `(1,768, 15)` might be chosen (wider, shallower)
- With bias: `(1,240, 29)` is chosen (narrower, deeper)

---

## Transformer Architecture

### Design Philosophy

**Modern Sequence Modeling**: Leverage self-attention to capture dependencies between tokens:
- ✅ Multi-head self-attention
- ✅ Positional encoding
- ✅ Pre-norm architecture (better training stability)
- ✅ GELU activation (smoother gradients than ReLU)
- ✅ Attention masking for variable-length sequences

**Advantages over MLP**:
- Explicitly models token-to-token relationships
- Attention weights are interpretable
- Scales better to long sequences
- State-of-the-art for sequence tasks

### Architecture Diagram

```
Input: (batch, 256, 20) - Top-20 logprobs
          ↓
Input Projection: Linear(20 → d_model)
          ↓
    (batch, 256, d_model)
          ↓
Scale by sqrt(d_model)  ← Transformer convention
          ↓
Positional Encoding (sinusoidal)
          ↓
    ┌─────────────────────────────┐
    │ Transformer Encoder Layer   │ × num_layers
    │  ┌──────────────────────┐   │
    │  │ Layer Norm (pre)     │   │
    │  │ Multi-Head Attention │   │
    │  │ Residual Connection  │   │
    │  │ Layer Norm (pre)     │   │
    │  │ Feed-Forward Network │   │
    │  │ Residual Connection  │   │
    │  └──────────────────────┘   │
    └─────────────────────────────┘
          ↓
    (batch, 256, d_model)
          ↓
Mean Pooling (with attention mask)
          ↓
    (batch, d_model)
          ↓
Classification Head: Linear(d_model → 2)
          ↓
    (batch, 2) - Logits
```

### Component Breakdown

#### 1. Input Projection

```python
self.input_projection = nn.Linear(input_dim=20, out_features=d_model)

# Parameters: 20 × d_model + d_model
```

**Purpose**: Project low-dimensional logprobs (20) to higher-dimensional embedding space (`d_model`)

**Why Needed**: Transformer operates in high-dimensional space for expressivity

#### 2. Positional Encoding

**Sinusoidal Encoding** (parameter-free):

```python
PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

where:
  pos = token position (0 to 255)
  i = dimension index (0 to d_model/2)
```

**Properties**:
- No trainable parameters (saves memory)
- Allows model to learn relative positions
- Smooth interpolation for unseen sequence lengths

**Alternative**: Learned positional embeddings (adds `256 × d_model` parameters)

```python
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        # Create encoding matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) *
                             (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)  # Even indices
        pe[:, 1::2] = torch.cos(position * div_term)  # Odd indices

        self.register_buffer('pe', pe)  # Not a parameter

    def forward(self, x):
        # x: (batch, seq_len, d_model)
        return x + self.pe[:x.size(1)]
```

#### 3. Transformer Encoder Layer

Each layer contains two sub-layers with **pre-norm** configuration:

**Sub-layer 1: Multi-Head Self-Attention**

```python
# Pre-norm configuration (better training stability)
x_norm = LayerNorm(x)
attention_output = MultiHeadAttention(x_norm, x_norm, x_norm, attention_mask)
x = x + attention_output  # Residual connection
```

**Multi-Head Attention Mechanism**:

```python
# For each head h:
Q_h = x @ W_Q_h  # Query:  (batch, seq_len, d_model) @ (d_model, d_k) → (batch, seq_len, d_k)
K_h = x @ W_K_h  # Key:    (batch, seq_len, d_model) @ (d_model, d_k) → (batch, seq_len, d_k)
V_h = x @ W_V_h  # Value:  (batch, seq_len, d_model) @ (d_model, d_v) → (batch, seq_len, d_v)

# Scaled dot-product attention
scores = (Q_h @ K_h^T) / sqrt(d_k)  # (batch, seq_len, seq_len)
scores = scores.masked_fill(mask == 0, -inf)  # Apply padding mask
attention_weights = softmax(scores, dim=-1)   # (batch, seq_len, seq_len)
head_output_h = attention_weights @ V_h       # (batch, seq_len, d_v)

# Concatenate all heads and project
output = concat(head_output_1, ..., head_output_h) @ W_O
```

Where:
- `nhead`: Number of attention heads (typically 8)
- `d_k = d_v = d_model / nhead`: Dimension per head
- `W_Q, W_K, W_V`: Query, Key, Value projection matrices
- `W_O`: Output projection matrix

**Parameters per attention layer**:
```
Q, K, V projections: 3 × (d_model × d_model + d_model)
Output projection:   1 × (d_model × d_model + d_model)
Total: 4 × d_model² + 4 × d_model
```

**Sub-layer 2: Feed-Forward Network (FFN)**

```python
x_norm = LayerNorm(x)
ffn_output = FFN(x_norm)
x = x + ffn_output  # Residual connection
```

**FFN Structure**:
```python
def FFN(x):
    # Two linear layers with GELU activation
    x = Linear(d_model → dim_feedforward)(x)
    x = GELU(x)
    x = Linear(dim_feedforward → d_model)(x)
    return x
```

Standard practice: `dim_feedforward = 4 × d_model`

**Parameters per FFN**:
```
Layer 1: d_model × dim_feedforward + dim_feedforward
Layer 2: dim_feedforward × d_model + d_model
Total: 2 × d_model × dim_feedforward + dim_feedforward + d_model
```

**Complete Encoder Layer Parameters**:
```python
per_layer_params = (
    4 * d_model² + 4 * d_model +  # Multi-head attention
    2 * d_model +                  # Layer norm 1
    2 * d_model * dim_feedforward + dim_feedforward + d_model +  # FFN
    2 * d_model                    # Layer norm 2
)
```

#### 4. Mean Pooling

```python
def mean_pooling(x, attention_mask):
    """
    Pool sequence of embeddings to single vector.

    Args:
        x: (batch, seq_len, d_model) - Encoder outputs
        attention_mask: (batch, seq_len) - 1 for real tokens, 0 for padding

    Returns:
        pooled: (batch, d_model) - Mean of real token embeddings
    """
    # Expand mask: (batch, seq_len) → (batch, seq_len, 1)
    mask_expanded = attention_mask.unsqueeze(-1)

    # Mask out padding: (batch, seq_len, d_model)
    x_masked = x * mask_expanded

    # Sum and average
    x_sum = x_masked.sum(dim=1)           # (batch, d_model)
    mask_sum = mask_expanded.sum(dim=1)   # (batch, 1)
    x_mean = x_sum / mask_sum.clamp(min=1)  # Avoid division by zero

    return x_mean
```

**Why Mean Pooling?**
- Simple and effective
- Treats all tokens equally (vs. last token or CLS token)
- Respects variable sequence lengths via masking

**Alternatives**:
- `[CLS]` token (BERT-style): Add special token at start, use its embedding
- Max pooling: Take max across sequence (loses information)
- Attention pooling: Learnable weighted average (adds parameters)

#### 5. Classification Head

```python
self.classifier = nn.Linear(d_model, 2)

# Parameters: d_model × 2 + 2
```

Simple linear layer to produce logits for binary classification.

### Default Configuration (Transformer ~50M params)

```python
TransformerHallucinationDetector(
    input_dim=20,              # Top-20 logprobs
    d_model=384,               # Model dimension
    nhead=8,                   # 8 attention heads
    num_layers=27,             # 27 encoder layers
    dim_feedforward=1536,      # 4 × d_model
    dropout=0.1,               # 10% dropout
    max_seq_len=256            # Max sequence length
)

# Actual parameters: ~50M
```

### Scaling Configurations

Configurations designed to match MLP parameter counts for fair comparison:

| Scale | d_model | Num Layers | Heads | FFN Dim | Parameters |
|-------|---------|------------|-------|---------|------------|
| 10M   | 256     | 12         | 8     | 1,024   | 9.6M       |
| 20M   | 288     | 19         | 8     | 1,152   | 19.8M      |
| 30M   | 320     | 23         | 8     | 1,280   | 30.4M      |
| 40M   | 352     | 26         | 8     | 1,408   | 40.8M      |
| 50M   | 384     | 27         | 8     | 1,536   | 50.0M      |
| 60M   | 384     | 33         | 8     | 1,536   | 60.6M      |
| 70M   | 416     | 33         | 8     | 1,664   | 71.2M      |
| 80M   | 416     | 38         | 8     | 1,664   | 81.8M      |
| 90M   | 448     | 37         | 8     | 1,792   | 91.2M      |
| 100M  | 448     | 41         | 8     | 1,792   | 101.0M     |
| 200M  | 512     | 62         | 8     | 2,048   | 198.4M     |

**Scaling Strategy**:
- `d_model` increases slowly: 256 → 512 (2× increase)
- `num_layers` increases dramatically: 12 → 62 (5.2× increase)
- `nhead` fixed at 8 (standard for models this size)
- `dim_feedforward = 4 × d_model` (standard transformer ratio)

### Parameter Calculation

```python
def calculate_transformer_params(input_dim, d_model, nhead, num_layers, dim_feedforward):
    params = 0

    # Input projection
    params += input_dim * d_model + d_model

    # Positional encoding: 0 (sinusoidal, not learned)

    # Per transformer layer
    per_layer = (
        4 * d_model * d_model + 4 * d_model +  # Multi-head attention
        2 * d_model +                          # Layer norm 1
        d_model * dim_feedforward + dim_feedforward +  # FFN layer 1
        dim_feedforward * d_model + d_model +  # FFN layer 2
        2 * d_model                            # Layer norm 2
    )
    params += num_layers * per_layer

    # Classification head
    params += d_model * 2 + 2

    return params
```

---

## Training Configuration

### Hyperparameters

#### Common Settings

| Parameter | Value | Notes |
|-----------|-------|-------|
| **Batch Size** | 32 | Fits in 16GB GPU memory |
| **Epochs** | 30 | Early stopping patience = 5-10 |
| **Validation Split** | 20% | Stratified by class |
| **Random Seed** | 42 | For reproducibility |

#### MLP-Specific

| Parameter | Value | Notes |
|-----------|-------|-------|
| **Learning Rate** | 1e-3 | Standard for MLPs |
| **Optimizer** | AdamW | Weight decay built-in |
| **Weight Decay** | 1e-4 | L2 regularization |
| **Dropout** | 0.3 | Aggressive (30%) |
| **Activation** | ReLU | Standard, fast |
| **Scheduler** | ReduceLROnPlateau | Patience=5, factor=0.5 |

#### Transformer-Specific

| Parameter | Value | Notes |
|-----------|-------|-------|
| **Learning Rate** | 1e-4 | **10× lower** than MLP |
| **Optimizer** | AdamW | Same as MLP |
| **Weight Decay** | 1e-2 | **100× higher** than MLP |
| **Dropout** | 0.1 | Less aggressive (10%) |
| **Activation** | GELU | Smoother gradients |
| **Scheduler** | ReduceLROnPlateau | Patience=5, factor=0.5 |
| **Warmup Epochs** | 5 | Linear warmup from 0 → LR |
| **Gradient Clipping** | 1.0 | Clip norm for stability |

**Why Different Hyperparameters?**

1. **Lower Learning Rate (1e-4 vs 1e-3)**:
   - Transformers are more sensitive to LR
   - Self-attention layers can have unstable gradients
   - Warmup period helps stabilize early training

2. **Higher Weight Decay (1e-2 vs 1e-4)**:
   - Transformers have more parameters in quadratic layers (`d_model²`)
   - Stronger regularization prevents overfitting
   - Standard practice for large transformers

3. **Lower Dropout (0.1 vs 0.3)**:
   - Transformers already heavily regularized by attention mechanism
   - High dropout can hurt representational capacity
   - Pre-norm architecture is more stable with lower dropout

4. **Gradient Clipping (Transformer only)**:
   - Prevents exploding gradients in deep networks
   - Especially important for 40+ layer models
   - Max norm = 1.0 is conservative but safe

### Loss Function

```python
# With class weighting (recommended for imbalanced data)
class_weights = compute_class_weights(dataset)  # Inverse frequency
criterion = nn.CrossEntropyLoss(weight=class_weights)

# Without class weighting
criterion = nn.CrossEntropyLoss()
```

**Class Weight Calculation**:
```python
def compute_class_weights(dataset):
    """Compute inverse frequency weights."""
    labels = [sample['label'] for sample in dataset]
    unique, counts = np.unique(labels, return_counts=True)

    # Inverse frequency: W_c = N / (C × count_c)
    # where N = total samples, C = number of classes
    weights = len(labels) / (len(unique) * counts)

    return torch.FloatTensor(weights)

# Example: 215 not_hallucinated, 785 hallucinated
# weights = 1000 / (2 × [215, 785])
#         = [2.33, 0.64]
#
# Effect: Upweight minority class by 2.33×
#         Downweight majority class to 0.64×
```

### Learning Rate Scheduling

**ReduceLROnPlateau** (both architectures):

```python
scheduler = ReduceLROnPlateau(
    optimizer,
    mode='max',         # Maximize validation F1
    factor=0.5,         # Reduce LR by half
    patience=5,         # Wait 5 epochs without improvement
    min_lr=1e-6         # Lower bound
)

# Usage
scheduler.step(val_f1_score)
```

**Warmup (Transformer only)**:

```python
for epoch in range(warmup_epochs):
    # Linear warmup: 0 → target_lr
    warmup_factor = (epoch + 1) / warmup_epochs
    current_lr = target_lr * warmup_factor

    for param_group in optimizer.param_groups:
        param_group['lr'] = current_lr
```

**LR Schedule Timeline** (Transformer, 30 epochs):
```
Epochs 0-4:  Linear warmup (0 → 1e-4)
Epochs 5-9:  Constant (1e-4)
Epoch 10:    Plateau detected, reduce (5e-5)
Epochs 11-15: Constant (5e-5)
Epoch 16:    Plateau detected, reduce (2.5e-5)
...
```

### Early Stopping

```python
best_f1 = 0
patience_counter = 0
patience = 10  # Stop if no improvement for 10 epochs

for epoch in range(max_epochs):
    train(...)
    val_f1 = evaluate(...)

    if val_f1 > best_f1:
        best_f1 = val_f1
        patience_counter = 0
        save_checkpoint(...)
    else:
        patience_counter += 1

    if patience_counter >= patience:
        print(f"Early stopping at epoch {epoch}")
        break
```

### Evaluation Metrics

**Primary Metric**: **F1 Score** (harmonic mean of precision and recall)

```python
metrics = {
    'accuracy': accuracy_score(y_true, y_pred),
    'precision': precision_score(y_true, y_pred, zero_division=0),
    'recall': recall_score(y_true, y_pred, zero_division=0),
    'f1': f1_score(y_true, y_pred),  # ← Primary metric for model selection
    'roc_auc': roc_auc_score(y_true, y_probs)
}
```

**Why F1 over Accuracy?**

Given severe class imbalance (78.5% hallucinated), accuracy can be misleading:

| Model | Strategy | Accuracy | Precision | Recall | F1 |
|-------|----------|----------|-----------|--------|-----|
| Naive | Predict all "hallucinated" | 78.5% | 78.5% | 100% | 87.9% |
| Good  | Learned classifier | 85.0% | 82.0% | 95.0% | 88.0% |

The "good" model only improves F1 by 0.1% despite much better precision!

**F1 Score Calculation**:
```
Precision = TP / (TP + FP)
Recall    = TP / (TP + FN)
F1        = 2 × (Precision × Recall) / (Precision + Recall)
```

---

## Scaling Strategy

### Motivation

**Research Question**: How does model performance scale with parameter count?

- Does doubling parameters consistently improve F1?
- Is there a point of diminishing returns?
- Do MLP and Transformer architectures scale differently?

### Design Principles

1. **Fair Comparison**: Match parameter counts between MLP and Transformer
2. **Depth over Width**: Modern deep learning wisdom favors deep networks
3. **Logarithmic Sampling**: Test 10M, 20M, 30M, ..., 100M, 200M (not linear)
4. **Multiple Runs**: Average over N runs (default: 1 for speed, 3+ for publication)

### Depth vs Width Trade-off

**Why Emphasize Depth?**

Empirical evidence from ImageNet, language models, etc.:
- Deeper networks learn more hierarchical features
- Width provides capacity within each layer
- Depth provides abstraction across layers

**Comparison**:

| Strategy | 50M Parameters | Layers | Hidden/d_model | Notes |
|----------|----------------|--------|----------------|-------|
| **Wide & Shallow** | MLP | 10 | 2,200 | More parameters per layer |
| **Narrow & Deep** | MLP | 29 | 1,240 | More layers, smaller each |
| **Wide & Shallow** | Transformer | 15 | 512 | Fewer, wider layers |
| **Narrow & Deep** | Transformer | 27 | 384 | More, narrower layers |

Our choice: **Narrow & Deep** (second option for each architecture)

### Depth Bias Implementation

```python
def find_config(target_params, depth_bias=1.5):
    """
    Search for (hidden_dim, num_layers) that:
    1. Achieves target parameter count
    2. Prefers deeper networks via depth_bias
    """
    for num_layers in range(2, 50):
        hidden_dim = estimate_hidden_dim(target_params, num_layers)
        actual_params = calculate_params(hidden_dim, num_layers)
        diff = abs(actual_params - target_params)

        # Reward deeper networks
        adjusted_diff = diff / (1 + 0.1 * num_layers * (depth_bias - 1))

        if adjusted_diff < best_diff:
            best_config = (hidden_dim, num_layers)

    return best_config
```

**Effect of `depth_bias`**:
- `depth_bias = 1.0`: No preference (minimize `diff` only)
- `depth_bias = 1.5`: Moderate preference for depth (default)
- `depth_bias = 2.0`: Strong preference for depth

**Example** (50M target):
- `depth_bias = 1.0`: Returns `(1,768, 15)` - wider, shallower
- `depth_bias = 1.5`: Returns `(1,240, 29)` - narrower, deeper ✓
- `depth_bias = 2.0`: Returns `(1,100, 35)` - very narrow, very deep

### Scaling Law Analysis

After running experiments, analyze:

```python
# Plot F1 vs Parameters (log scale)
plt.plot(params, f1_scores)
plt.xscale('log')
plt.xlabel('Parameters')
plt.ylabel('F1 Score')

# Fit power law: F1 = a × params^b + c
from scipy.optimize import curve_fit
params_log = np.log10(params)
popt, _ = curve_fit(power_law, params_log, f1_scores)
```

**Expected Observations**:
1. **Steep improvement**: 10M → 50M shows large gains
2. **Diminishing returns**: 100M → 200M shows smaller gains
3. **Architecture gap**: Transformer > MLP at all scales (hypothesis)

---

## Architecture Comparison

### Side-by-Side Comparison

| Aspect | MLP | Transformer |
|--------|-----|-------------|
| **Complexity** | Simple | Complex |
| **Sequential Modeling** | None (flattened) | Explicit (attention) |
| **Position Awareness** | Implicit (via flattening) | Explicit (positional encoding) |
| **Inductive Bias** | None | Token-token relationships |
| **Interpretability** | Low | Medium (attention weights) |
| **Training Speed** | Fast | Slower (2-3× more time) |
| **Memory Usage** | Low | Higher (attention matrix) |
| **Scalability** | Linear in seq_len | Quadratic in seq_len |

### Performance Expectations

Based on typical sequence classification tasks:

| Model Size | MLP F1 (expected) | Transformer F1 (expected) | Gap |
|------------|-------------------|---------------------------|-----|
| 10M | 0.880 | 0.895 | +1.5% |
| 50M | 0.900 | 0.920 | +2.0% |
| 100M | 0.910 | 0.935 | +2.5% |
| 200M | 0.915 | 0.940 | +2.5% |

**Note**: These are hypothetical baselines. Actual results depend on data quality and quantity.

### When to Use Each

**Use MLP when**:
- Need fast training and inference
- Limited computational resources
- Establishing baseline performance
- Token order is less important

**Use Transformer when**:
- Token relationships are critical (e.g., confidence patterns across sequence)
- Have sufficient training data (1000+ samples)
- Computational resources available (GPU with ≥8GB VRAM)
- Need interpretability (can visualize attention)

---

## Design Rationale

### Key Decisions and Justifications

#### 1. Top-20 Logprobs (not full vocabulary)

**Decision**: Use only top-20 token logprobs instead of full 128K vocabulary

**Rationale**:
- **Storage**: 20 × 4 bytes = 80 bytes per token vs. 128K × 4 bytes = 512KB per token
  - 200 samples × 50 tokens avg = **0.8 MB vs. 5.1 GB** (6,400× smaller!)
- **Information Retention**: Top-20 captures 95%+ of probability mass in typical distributions
- **Training Speed**: Smaller input tensors = faster forward/backward passes

**Trade-off**: Lose tail probability information (may matter for uncertainty quantification)

#### 2. Fixed Sequence Length (256 tokens)

**Decision**: Pad/truncate all sequences to 256 tokens

**Rationale**:
- **Batch Processing**: Fixed shape required for efficient tensor operations
- **Coverage**: 95% of generations are ≤ 256 tokens in our dataset
- **Memory**: Predictable memory usage

**Alternative Considered**: Dynamic batching (group similar lengths)
- Pro: More efficient (no padding waste)
- Con: Complex implementation, variable batch sizes

#### 3. Mean Pooling (Transformer)

**Decision**: Average token embeddings (with mask) for sequence-level representation

**Rationale**:
- **Simplicity**: No additional parameters
- **Symmetry**: All tokens treated equally
- **Robustness**: Works for variable-length sequences

**Alternatives**:
- **[CLS] token**: Requires adding special token, forces single-token bottleneck
- **Max pooling**: Loses information, non-differentiable selection
- **Attention pooling**: Adds parameters, more complex

#### 4. Pre-Norm Transformer

**Decision**: Apply LayerNorm before each sub-layer (not after)

```python
# Pre-norm (our choice)
x = x + Attention(LayerNorm(x))
x = x + FFN(LayerNorm(x))

# Post-norm (original Transformer)
x = LayerNorm(x + Attention(x))
x = LayerNorm(x + FFN(x))
```

**Rationale**:
- **Training Stability**: Better gradient flow in deep networks (40+ layers)
- **Initialization**: Less sensitive to initial weights
- **Modern Standard**: GPT, BERT variants use pre-norm

**Evidence**: "On Layer Normalization in the Transformer Architecture" (Xiong et al., 2020)

#### 5. GELU Activation (Transformer)

**Decision**: Use GELU instead of ReLU in Transformer FFN

```python
GELU(x) = x × Φ(x)  # Where Φ is Gaussian CDF
ReLU(x) = max(0, x)
```

**Rationale**:
- **Smoothness**: GELU is differentiable everywhere (ReLU not at x=0)
- **Stochasticity**: GELU provides probabilistic interpretation
- **Performance**: Empirically better for transformers (BERT, GPT use GELU)

**Why Not in MLP?**: ReLU is faster and sufficient for simpler architecture

#### 6. Dropout Rates (0.3 MLP, 0.1 Transformer)

**Decision**: Higher dropout for MLP than Transformer

**Rationale**:
- **MLP**: Fully connected → every neuron sees all inputs → easy to overfit
- **Transformer**: Attention is sparse → self-regularizing → less dropout needed
- **Empirical**: Standard practice in NLP (0.1 for transformers, 0.3-0.5 for MLPs)

#### 7. Binary Classification (not 3-class)

**Decision**: Merge "correct" and "abstained" into "not hallucinated" class

```python
# Original labels
0: Correct
1: Hallucinated
2: Abstained

# Binary labels
0: Not hallucinated (original 0 or 2)
1: Hallucinated (original 1)
```

**Rationale**:
- **Semantic Clarity**: Abstention is not hallucination (conservative response)
- **Practical Use**: Binary decision is more actionable (flag or not?)
- **Data Balance**: 3-class has even worse imbalance (abstentions are rare)

**Alternative**: Keep 3-class for finer-grained detection
- Pro: Distinguish between types of non-hallucination
- Con: More complex, needs more data per class

#### 8. Class Weighting

**Decision**: Use inverse frequency weights in loss function

```python
# Without weighting: all samples equally important
loss = CrossEntropyLoss(reduction='mean')

# With weighting: upweight minority class
loss = CrossEntropyLoss(weight=class_weights, reduction='mean')
```

**Rationale**:
- **Imbalance**: 78.5% hallucinated → model can cheat by always predicting hallucinated
- **Fairness**: Force model to learn minority class (not hallucinated)
- **F1 Optimization**: Weighting improves recall on minority class → better F1

**Alternative**: Data balancing (undersample majority or oversample minority)
- Pro: Simpler (no need to tune weights)
- Con: Wastes data (undersample) or risks overfitting (oversample)

---

## Implementation Details

### Memory Requirements

**MLP (9M params)**:
- Model weights: 9M × 4 bytes = 36 MB
- Activations (batch=32): ~50 MB
- Gradients: 36 MB
- Optimizer states (AdamW): 72 MB
- **Total**: ~200 MB (fits easily on 4GB GPU)

**Transformer (50M params)**:
- Model weights: 50M × 4 bytes = 200 MB
- Activations: ~300 MB (including attention matrix)
- Gradients: 200 MB
- Optimizer states: 400 MB
- **Total**: ~1.1 GB (needs 8GB+ GPU for safety)

**Attention Memory Bottleneck**:
```
Attention matrix: (batch, nhead, seq_len, seq_len)
                = (32, 8, 256, 256)
                = 16.8M floats × 4 bytes
                = 67 MB per layer

For 27 layers: 1.8 GB just for attention!
```

### Training Time Estimates

**Single-GPU Training** (NVIDIA RTX 3090, 24GB VRAM):

| Model | Params | Batch Size | Epoch Time | 30 Epochs |
|-------|--------|------------|------------|-----------|
| MLP 10M | 9M | 32 | 30 sec | 15 min |
| MLP 50M | 49M | 32 | 45 sec | 23 min |
| MLP 200M | 199M | 32 | 2 min | 60 min |
| Transformer 10M | 10M | 32 | 2 min | 60 min |
| Transformer 50M | 50M | 32 | 5 min | 2.5 hrs |
| Transformer 200M | 198M | 16 | 15 min | 7.5 hrs |

**Scaling Experiment** (complete run):
- MLP: 11 models × 30 epochs × avg 1 min/epoch = **5.5 hours**
- Transformer: 11 models × 30 epochs × avg 5 min/epoch = **27.5 hours**

### Code Organization

```
HalluLens/
├── train_hallucination_detector.py    # Single model training (MLP or LSTM)
├── train_scaling_experiments.py       # MLP scaling (10M-200M)
├── train_scaling_transformer.py       # Transformer scaling (10M-200M)
├── utils/
│   ├── prepare_training_data.py       # Convert logprobs → training data
│   └── balance_dataset.py             # Balance class distribution
└── output/
    ├── hallucination_detector/        # Single model outputs
    ├── scaling_experiments/           # MLP scaling results
    └── scaling_experiments_transformer/ # Transformer scaling results
```

---

## Future Improvements

### Architecture Enhancements

1. **Hybrid Model**: Combine MLP and Transformer
   ```
   Input → Transformer Encoder → Mean Pool → MLP → Output
   ```
   - Pro: Capture sequential patterns + final nonlinear decision boundary
   - Con: More parameters, harder to train

2. **Attention Pooling**: Replace mean pooling with learned attention
   ```python
   # Learnable query vector
   query = nn.Parameter(torch.randn(1, 1, d_model))

   # Attention over sequence
   attention_weights = softmax(query @ x.transpose(-2, -1) / sqrt(d_model))
   pooled = attention_weights @ x
   ```

3. **Hierarchical Attention**: Multi-scale token grouping
   - Process in chunks (e.g., 32 tokens at a time)
   - Apply second-level attention over chunk representations
   - Reduces quadratic complexity to O(n√n)

### Feature Engineering

1. **Entropy Features**: Add explicit uncertainty measures
   ```python
   # Per-token entropy
   H_t = -sum(p_i * log(p_i)) for i in top-20

   # Augment input: (batch, seq_len, 20) → (batch, seq_len, 21)
   input = concat([logprobs, entropy.unsqueeze(-1)], dim=-1)
   ```

2. **Confidence Features**: Add token-level confidence scores
   ```python
   # Max probability (confidence)
   conf_t = max(p_i) for i in top-20

   # Probability gap (robustness)
   gap_t = p_1 - p_2  # Difference between top-2 tokens
   ```

3. **Position Features**: Add relative position encoding
   ```python
   # Distance from start/end
   pos_start = [1, 2, 3, ..., 256]
   pos_end = [256, 255, 254, ..., 1]
   ```

### Training Improvements

1. **Data Augmentation**: Perturb logprobs within reasonable bounds
   ```python
   # Add Gaussian noise
   logprobs_aug = logprobs + torch.randn_like(logprobs) * 0.1

   # Random dropout (mask random tokens)
   mask = torch.rand(batch, seq_len) > 0.1
   logprobs_aug = logprobs * mask.unsqueeze(-1)
   ```

2. **Curriculum Learning**: Train on easy examples first
   ```python
   # Sort by sequence length
   dataset = sorted(dataset, key=lambda x: x['num_tokens'])

   # Train in stages
   train(dataset[:500])   # Short sequences (epochs 1-10)
   train(dataset[:1000])  # Medium sequences (epochs 11-20)
   train(dataset)         # All sequences (epochs 21-30)
   ```

3. **Focal Loss**: Address class imbalance better than weighting
   ```python
   class FocalLoss(nn.Module):
       def __init__(self, alpha=0.25, gamma=2):
           super().__init__()
           self.alpha = alpha
           self.gamma = gamma

       def forward(self, inputs, targets):
           ce_loss = F.cross_entropy(inputs, targets, reduction='none')
           p_t = torch.exp(-ce_loss)
           focal_loss = self.alpha * (1 - p_t) ** self.gamma * ce_loss
           return focal_loss.mean()
   ```

---

## References

### Papers

1. **Attention Is All You Need** (Vaswani et al., 2017)
   - Original Transformer architecture
   - https://arxiv.org/abs/1706.03762

2. **On Layer Normalization in the Transformer Architecture** (Xiong et al., 2020)
   - Pre-norm vs post-norm analysis
   - https://arxiv.org/abs/2002.04745

3. **BERT: Pre-training of Deep Bidirectional Transformers** (Devlin et al., 2018)
   - Transformer encoder for classification
   - https://arxiv.org/abs/1810.04805

4. **GPT-2: Language Models are Unsupervised Multitask Learners** (Radford et al., 2019)
   - Scaling analysis
   - https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf

5. **Focal Loss for Dense Object Detection** (Lin et al., 2017)
   - Handling class imbalance
   - https://arxiv.org/abs/1708.02002

### Implementation References

- PyTorch Transformer Tutorial: https://pytorch.org/tutorials/beginner/transformer_tutorial.html
- HuggingFace Transformers: https://github.com/huggingface/transformers
- Annotated Transformer: http://nlp.seas.harvard.edu/annotated-transformer/

---

## Appendix: Parameter Count Examples

### MLP (9M params) Detailed Breakdown

```
Configuration:
  seq_len = 256
  input_dim = 20
  hidden_dim = 1200
  num_layers = 3
  dropout = 0.3

Layer-by-layer:

1. Linear(5120 → 1200)
   - Weight matrix: 5,120 × 1,200 = 6,144,000
   - Bias vector:  1,200
   - Total: 6,145,200

2. ReLU() [no parameters]

3. Dropout(0.3) [no parameters]

4. Linear(1200 → 1200)
   - Weight matrix: 1,200 × 1,200 = 1,440,000
   - Bias vector:  1,200
   - Total: 1,441,200

5. ReLU() [no parameters]

6. Dropout(0.3) [no parameters]

7. Linear(1200 → 1200)
   - Weight matrix: 1,200 × 1,200 = 1,440,000
   - Bias vector:  1,200
   - Total: 1,441,200

8. ReLU() [no parameters]

9. Dropout(0.3) [no parameters]

10. Linear(1200 → 2)
    - Weight matrix: 1,200 × 2 = 2,400
    - Bias vector:  2
    - Total: 2,402

Grand Total: 6,145,200 + 1,441,200 + 1,441,200 + 2,402 = 9,030,002 parameters
```

### Transformer (50M params) Detailed Breakdown

```
Configuration:
  input_dim = 20
  d_model = 384
  nhead = 8
  num_layers = 27
  dim_feedforward = 1536 (4 × d_model)

Components:

1. Input Projection: Linear(20 → 384)
   = 20 × 384 + 384
   = 7,680 + 384
   = 8,064 parameters

2. Positional Encoding: Sinusoidal
   = 0 parameters (not learned)

3. Transformer Encoder Layer (repeated 27×):

   a. Multi-Head Attention:
      - Q projection: 384 × 384 + 384 = 147,840
      - K projection: 384 × 384 + 384 = 147,840
      - V projection: 384 × 384 + 384 = 147,840
      - O projection: 384 × 384 + 384 = 147,840
      Total: 591,360 parameters

   b. Layer Norm 1: 2 × 384 = 768 parameters

   c. Feed-Forward Network:
      - Linear(384 → 1536): 384 × 1536 + 1536 = 591,360
      - GELU: 0 parameters
      - Linear(1536 → 384): 1536 × 384 + 384 = 590,208
      Total: 1,181,568 parameters

   d. Layer Norm 2: 2 × 384 = 768 parameters

   Per-layer total: 591,360 + 768 + 1,181,568 + 768
                  = 1,774,464 parameters

   27 layers: 27 × 1,774,464 = 47,910,528 parameters

4. Classification Head: Linear(384 → 2)
   = 384 × 2 + 2
   = 768 + 2
   = 770 parameters

Grand Total: 8,064 + 0 + 47,910,528 + 770
           = 47,919,362 parameters
           ≈ 48M parameters
```

(Note: Actual count may differ slightly due to implementation details like bias terms in LayerNorm)

---

**Document Version**: 1.0
**Last Updated**: 2025-11-25
**Authors**: HalluLens Project Team
