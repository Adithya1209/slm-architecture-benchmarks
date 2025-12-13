# SLM Architecture Benchmarks

A comparative study of **Linear**, **MLP**, **Attention**, and **Transformer** architectures for language modeling. This project investigates the scaling laws, FLOPs-to-performance trade-offs, and generalization gaps across character-level (Tiny Shakespeare) and word-level (PTB, WikiText-2) datasets.

## Key Findings

* **Generalization vs. Fitting:** While MLPs achieved the lowest training loss (memorization), **Transformers achieved the highest Test Log-Likelihood (-1.55)**, proving superior generalization.
* **The "Depth" Scaling Law:** Transformers showed consistent monotonic improvement with increased depth (layers), whereas Linear models degraded with longer contexts due to overfitting.
* **Compute Efficiency:** Despite higher computational cost (FLOPs), Transformers provide the best return on investment for generalization performance compared to simpler baselines.

## Architectures Implemented

1.  **Linear Baseline:** Embedding $\to$ Flatten $\to$ Linear Projection.
2.  **MLP:** Adds non-linearity (ReLU) and hidden dimensions to capture feature interactions.
3.  **Attention-Only:** Multi-Head Self-Attention $\to$ Linear (isolates the mixing mechanism).
4.  **Transformer:** Full decoder-only block with LayerNorm, MHSA, and Feed-Forward networks.

## Results

### Character-Level (Tiny Shakespeare)
| Model | Configuration | Test Log-Likelihood |
| :--- | :--- | :--- |
| **Transformer** | **4 Layers** | **-1.55** |
| MLP | Hidden Dim 256 | -1.60 |
| Attention | 8 Heads | -1.75 |
| Linear | Context 16 | -2.06 |

### Word-Level (PTB & WikiText-2)
Scaling analysis on larger vocabularies (10k - 33k) confirmed that Test Log-Likelihood improves logarithmically with cumulative training FLOPs, showing diminishing returns at the tail end of training.

## Usage

### Prerequisites
* Python 3.8+
* PyTorch
* Matplotlib

### Running the Benchmarks
To reproduce the full suite of experiments:

```bash
python run_me.py
