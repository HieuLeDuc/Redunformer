# Redunformer — Complete Project Walkthrough

**Project Seminar: Redundancy in Large Language Models — SS 2026**
**Group 9: Block / Layer-Level Redundancy**
**Team**: Alperen Efe Özarslan, Duc Hieu Le, Dang Quang Tran, Ahmet Namik Bayazit


---

## Table of Contents

1. [The Big Picture](#1-the-big-picture)
2. [What is a Large Language Model?](#2-what-is-a-large-language-model)
3. [How GPT-2 Works (Simplified)](#3-how-gpt-2-works-simplified)
4. [What is Redundancy and Why Does It Matter?](#4-what-is-redundancy-and-why-does-it-matter)
5. [Project Timeline Overview](#5-project-timeline-overview)
6. [Weeks 1–2: Baseline Pipeline](#6-weeks-12-baseline-pipeline)
7. [Weeks 3–4: Group Proposal](#7-weeks-34-group-proposal)
8. [Weeks 5–8: Redundancy Measurement](#8-weeks-58-redundancy-measurement)
9. [Results and What They Mean](#9-results-and-what-they-mean)
10. [Codebase Guide](#10-codebase-guide)
11. [How to Run Everything](#11-how-to-run-everything)

---

## 1. The Big Picture

Our seminar studies **redundancy in Large Language Models (LLMs)**. The core question:

> **Do all parts of a language model actually contribute meaningfully, or are some parts just dead weight?**

If we can identify the "dead weight" parts, we can potentially **remove them** to make models smaller and faster — without losing much quality. Think of it like a building: if you discover that some support beams aren't actually holding anything up, you could remove them and save material.

Our group focuses on **block/layer-level redundancy** — asking whether entire layers of the model can be removed.

---

## 2. What is a Large Language Model?

A **Large Language Model (LLM)** is a program that has been trained to predict text. Given some input text, it predicts what word (or "token") comes next.

For example:
```
Input:  "The cat sat on the ___"
Output: "mat"  (with high probability)
```

The model doesn't "understand" language the way humans do. Instead, it has learned statistical patterns from billions of words of text. It knows that "mat" often follows "the cat sat on the" because it saw similar patterns during training.

### Tokens

LLMs don't work with whole words — they work with **tokens**. A token is a piece of a word:

```
"understanding" → ["under", "standing"]
"the"           → ["the"]
"ChatGPT"       → ["Chat", "G", "PT"]
```

GPT-2 uses a vocabulary of **50,257 tokens** — every possible input and output is made up of combinations of these tokens.

### Parameters

A model's knowledge is stored as **parameters** — millions of numbers (also called "weights") that were adjusted during training. GPT-2 has **124 million** parameters. Larger models like GPT-4 have hundreds of billions.

---

## 3. How GPT-2 Works (Simplified)

GPT-2 is a **Transformer** model. Here's the key idea:

### The Layer Stack

GPT-2 is built from **12 identical blocks** (called "transformer blocks" or "layers") stacked on top of each other, like floors in a building:

```
Input tokens
    │
    ▼
┌─────────────────┐
│  Embedding       │  ← Convert tokens into numbers (vectors)
└────────┬────────┘
         ▼
┌─────────────────┐
│  Block 0         │  ← First transformer block
└────────┬────────┘
         ▼
┌─────────────────┐
│  Block 1         │
└────────┬────────┘
         ▼
       ... (blocks 2–9)
         ▼
┌─────────────────┐
│  Block 10        │
└────────┬────────┘
         ▼
┌─────────────────┐
│  Block 11        │  ← Last transformer block
└────────┬────────┘
         ▼
    Output prediction
    ("next token")
```

### What Each Block Does

Each transformer block does two things:

1. **Attention** — looks at all the other tokens in the input and decides which ones are relevant. ("To predict the next word after 'The cat sat on the ___', I should pay attention to 'cat' and 'sat'.")

2. **Feed-Forward Network (FFN)** — processes the information from the attention step through a small neural network.

### Hidden States

As the input flows through each block, it exists as a **hidden state** — a list of numbers (a "vector") that represents the model's current understanding of each token. Each block takes in a hidden state and produces a modified hidden state:

```
Hidden state entering Block 0  →  Block 0 processes it  →  Hidden state leaving Block 0
                                                                      │
                                                                      ▼
                                                            (this becomes the input
                                                             to Block 1)
```

The hidden state starts as a raw token embedding and, layer by layer, gets refined into something that's useful for predicting the next token.

### The Residual Connection (Important!)

There's a crucial design choice in Transformers: each block doesn't *replace* the hidden state — it *adds to* it:

```
Output of Block i  =  Input of Block i  +  What Block i computed
```

This is called a **residual connection** (or "skip connection"). It means that if a block computes "nothing useful", the input just passes through unchanged. This is directly relevant to redundancy: **a redundant block is one whose addition is basically zero**.

---

## 4. What is Redundancy and Why Does It Matter?

### Our Definition

> **A block is redundant if its output is nearly identical to its input** — meaning the block barely changes the hidden state, so skipping it would leave the model's behavior almost unchanged.

### Why Care?

LLMs are expensive to run:
- **Memory**: Storing 124M parameters takes ~250 MB (GPT-2). Larger models take tens of GB.
- **Compute**: Every token must pass through every block. More blocks = slower.
- **Cost**: Running LLMs at scale costs real money in GPU time.

If we can identify and remove redundant blocks, we get a **smaller, faster model** that still works well. This is called **model compression** or **pruning**.

### Our Approach (from ShortGPT paper)

We follow the method from **"ShortGPT: Layers in Large Language Models are More Redundant Than You Expect"** (Men et al., 2024). The paper showed that in large models (7B+ parameters), about 25% of layers can be removed with only 8% performance loss. We're testing whether this holds for the much smaller GPT-2 (124M).

---

## 5. Project Timeline Overview

| Weeks | Phase | Status |
|-------|-------|--------|
| **1–2** | Baseline pipeline — get GPT-2 running, measure its starting performance | ✅ Done |
| **3–4** | Background reading + group proposal — decide what to measure and how | ✅ Done |
| **5–8** | **Redundancy measurement** — implement metrics, generate plots | ✅ Done |
| 9–10 | Intervention — actually remove layers, measure performance impact | ⬜ Next |
| 11–12 | Extensions — recovery fine-tuning, model-size comparisons | ⬜ Future |
| 13–16 | Final analysis and presentation | ⬜ Future |

---

## 6. Weeks 1–2: Baseline Pipeline

### Goal

Before we can measure redundancy, we need to know how well the model performs *without any changes*. This gives us a **baseline** to compare against.

### What We Built

A pipeline that:
1. **Loads GPT-2** from HuggingFace (a model repository, like GitHub but for AI models)
2. **Loads WikiText-2** — a standard text dataset made from Wikipedia articles (~2 million tokens)
3. **Computes perplexity** — our main performance metric

### Perplexity — How We Measure Quality

**Perplexity** measures how "surprised" the model is by the text. Lower is better.

Intuition: Imagine the model reads the sentence "The cat sat on the mat." At each word, it predicts the next:
- After "The" → predicts "cat" with probability 0.05 (many words could follow "The")
- After "The cat sat on the" → predicts "mat" with probability 0.40 (much more predictable)

Perplexity is roughly the *average number of words the model is choosing between* at each step. A perplexity of 25 means the model is, on average, as uncertain as if it were picking from 25 equally likely options.

**The math** (simplified):

```
Perplexity = exp(average negative log probability of each token)
```

In plain terms: we take every token in the test set, ask "how probable did the model think this token was?", average all those (log) probabilities, and convert back. A perfect model that always predicts the right token would have perplexity = 1.

### The Sliding Window Problem

GPT-2 can only look at **1,024 tokens at a time** (its "context window"). But WikiText-2 has ~287,000 tokens. So we use a **sliding window**:

```
Tokens: [0 .............. 287,643]

Window 1: [0    ─────── 1023]
Window 2:      [512 ─────── 1535]       ← overlaps with Window 1 by 512 tokens
Window 3:           [1024 ─────── 2047]
...
```

The windows overlap by `stride=512` tokens. The overlapping portion gives the model context, but we only count the *non-overlapping* tokens when computing perplexity (to avoid double-counting).

### Baseline Result

```
GPT-2 (124M, 12 layers) on WikiText-2: Perplexity ≈ 25.18
```

This means the unmodified GPT-2 is, on average, choosing between ~25 options at each step. This is our reference point — if we remove layers and perplexity goes up dramatically, those layers were important.

### Code

| File | What it does |
|------|-------------|
| `src/redundancy/models.py` | Loads GPT-2 from HuggingFace, auto-selects the best device (GPU > Apple Silicon > CPU) |
| `src/redundancy/data.py` | Loads WikiText-2 and creates the sliding windows |
| `src/redundancy/eval.py` | Computes perplexity using the sliding-window method |
| `scripts/run_baseline.py` | Main script that ties everything together |
| `src/utils/__init__.py` | Config loading, result saving, summary printing |

---

## 7. Weeks 3–4: Group Proposal

We wrote a one-page proposal (`Group_Proposal_Block_Level.pdf`) that defined:

1. **What redundancy means for us**: A block is redundant if its output ≈ its input (it doesn't change the hidden state)
2. **Primary metric**: Block Influence (BI) from ShortGPT
3. **Additional metrics**: Linear CKA, cosine similarity heatmaps, residual-update norms
4. **Models**: GPT-2 small (124M, 12 layers), with GPT-2 medium (355M, 24 layers) as an extension
5. **First intervention**: One-shot layer removal (delete the least important layers, no retraining)

---

## 8. Weeks 5–8: Redundancy Measurement

This is the core of our work so far. We implemented **four measurement methods** to answer: "Which layers are redundant?"

### 8.1 Extracting Hidden States

Before we can measure anything, we need the hidden states from every layer. We run GPT-2 on our WikiText-2 calibration data with `output_hidden_states=True`, which tells the model to save the hidden state at every layer boundary:

```
model(input_tokens, output_hidden_states=True)
  → returns 13 hidden states:
      H₀  = embedding output (before any transformer block)
      H₁  = output of Block 0
      H₂  = output of Block 1
      ...
      H₁₂ = output of Block 11
```

Each hidden state is a matrix of shape `(n_tokens × 768)`, where 768 is GPT-2's hidden dimension (each token is represented by 768 numbers).

We run this over 100 sliding windows (102,400 tokens total) to get stable measurements.

**Code**: `extract_hidden_states()` in `src/redundancy/metrics.py`

---

### 8.2 Block Influence (BI) — Our Primary Metric

**What it measures**: How much each block changes the hidden state direction.

**Intuition**: Imagine you're walking through a corridor with 12 doors. At each door, you might change direction slightly. Block Influence measures the angle of that direction change. If you walk straight through a door without turning at all, that door had zero influence — it's redundant.

**The math**:

```
BI_i = 1 − average( cosine_similarity(H_i, H_{i+1}) )
```

Where:
- `H_i` is the hidden state *entering* Block i (one vector per token)
- `H_{i+1}` is the hidden state *leaving* Block i
- `cosine_similarity` measures how aligned two vectors are (1.0 = same direction, 0.0 = perpendicular, -1.0 = opposite)

If the hidden state doesn't change direction at all, cosine similarity = 1.0, so BI = 0 → **redundant**.
If the hidden state changes direction a lot, cosine similarity is low, so BI is high → **important**.

**What cosine similarity means visually**:

```
High cosine similarity (≈1.0):         Low cosine similarity (≈0.5):
    →→                                     →
    (both vectors point the same way)        ↗ (vectors point in different directions)
```

**Code**: `compute_block_influence()` in `src/redundancy/metrics.py`

---

### 8.3 Residual-Update Norms — A Cross-Check

**What it measures**: How much each block changes the hidden state *magnitude* (size), not just direction.

**Intuition**: If BI measures the angle of your direction change at each door, residual-update norm measures the *step size* — how far you moved.

**The math**:

```
norm_i = average( ‖H_{i+1} − H_i‖₂ )
```

This is just the Euclidean distance (like the distance formula from geometry class) between the hidden state before and after each block, averaged across all tokens.

- Small norm → the block didn't change the hidden state much → redundant
- Large norm → the block made big changes → important

We use this as a **cross-check** for BI. If a layer has low BI *and* low residual norm, we can be more confident it's actually redundant.

**Code**: `compute_residual_norms()` in `src/redundancy/metrics.py`

---

### 8.4 Cosine Similarity Matrix — Layer-to-Layer Comparison

**What it measures**: How similar every pair of layers is to every other pair.

**Intuition**: Instead of just comparing adjacent layers (Block 2 vs Block 3), we compare *every* layer with *every* other layer. This gives us a 13×13 matrix (13 because we have the embedding + 12 blocks). If two distant layers have very similar hidden states, it means all the layers between them are collectively redundant — they didn't change the representation much.

**The math**:

For each pair of layers (i, j):
```
similarity(i, j) = average cosine_similarity(H_i, H_j)
```

averaged across all tokens. This gives us a symmetric matrix where entry (i, j) tells us how similar layer i and layer j are.

**Code**: `compute_cosine_similarity_matrix()` in `src/redundancy/metrics.py`

---

### 8.5 Linear CKA — A More Principled Similarity Measure

**What it measures**: The same thing as cosine similarity (how similar are two layers' representations?), but using a more mathematically rigorous method.

**Why not just use cosine similarity?** Cosine similarity compares individual token vectors. But what we really care about is whether two layers encode the *same information structure* — do they organize tokens in the same way? CKA (Centered Kernel Alignment) captures this.

**Intuition**: Imagine two photographers take pictures of the same group of people. Cosine similarity asks "do the photos look identical?" CKA asks "do the photos preserve the same relationships between people?" (e.g., are the same people standing close together?) CKA is more useful because two layers might represent the same information in different coordinate systems.

**The math** (Linear CKA, from Kornblith et al., 2019):

```
CKA(X, Y) = ‖Y^T X‖²_F / (‖X^T X‖_F · ‖Y^T Y‖_F)
```

Where:
- X and Y are hidden-state matrices (tokens × dimensions) for two layers, centered (mean subtracted)
- `‖·‖_F` is the Frobenius norm (like Euclidean distance, but for matrices — just square every element, sum them up, and take the square root)
- `Y^T X` is a matrix multiplication that captures the cross-correlation between the two representations

CKA = 1.0 means the two layers encode identical structure. CKA = 0.0 means completely unrelated.

**Code**: `compute_linear_cka()` in `src/redundancy/metrics.py`

---

## 9. Results and What They Mean

We ran all four measurements on GPT-2 (124M, 12 layers) using 100 calibration windows from WikiText-2.

### 9.1 Block Influence Scores

![Block Influence bar chart](experiments/figures/bi_scores_gpt2_20260718_144732.png)

| Layer | BI Score | What it means |
|-------|----------|--------------|
| **L0** | **0.8192** | 🔴 By far the most important layer — transforms raw token embeddings into contextualized representations |
| L1 | 0.0312 | 🔵 Very redundant — barely changes the representation |
| L2 | 0.0337 | 🔵 Very redundant |
| L3 | 0.0326 | 🔵 Very redundant |
| **L4** | **0.0294** | 🔵 **Most redundant layer** — changes the hidden state direction by only ~3% |
| L5 | 0.0380 | 🔵 Redundant |
| L6 | 0.0385 | 🔵 Redundant |
| L7 | 0.0464 | 🔵 Slightly less redundant |
| L8 | 0.0442 | 🔵 Slightly less redundant |
| L9 | 0.0521 | 🔵 Moderate |
| L10 | 0.0787 | 🟡 Less redundant — starts preparing the final output |
| **L11** | **0.6849** | 🔴 Second most important — final transformation before output |

**Key insight**: This matches ShortGPT's finding perfectly — **the first and last layers are critical, middle layers are highly redundant**. The pattern is like a U-shape: important → flat redundancy → important.

---

### 9.2 Residual-Update Norms

![Residual norms bar chart](experiments/figures/residual_norms_gpt2_20260718_144732.png)

The norms tell a slightly different story than BI:
- **L1–L4 have the smallest norms** (~15–17), confirming they're the most redundant
- **Norms grow monotonically** from L1 to L11 (15 → 276), suggesting later layers make increasingly large updates
- **L11 has a massive norm** (276) — it's doing a huge transformation to prepare the output

**Why does L11 have both high BI (0.68) AND the highest norm (276)?** Because it both changes the direction *and* the magnitude of the hidden state dramatically. It's transforming the representation from "understanding the text" to "predicting the next token".

---

### 9.3 Cosine Similarity Heatmap

![Cosine similarity heatmap](experiments/figures/cosine_heatmap_gpt2_20260718_144732.png)

**How to read this**: Each cell shows how similar two layers' representations are. Red = very similar (≈1.0), Blue = very different (≈0.0).

**What we see**:
- **The embedding (Emb) is different from everything** — the top row and left column are blue
- **Adjacent layers are very similar** — the bright red diagonal band (e.g., L5↔L6 = 0.96)
- **Middle layers form a warm cluster** — L1 through L10 are all somewhat similar to each other
- **L11 is completely different from all other layers** — the bottom row is deep blue (cosine sim ≈ 0.02–0.13). It operates in a totally different representation space

---

### 9.4 Linear CKA Heatmap

![Linear CKA heatmap](experiments/figures/cka_heatmap_gpt2_20260718_144732.png)

**This is the most revealing plot.** CKA shows three distinct regimes:

1. **{Emb, L0}** — Input processing cluster (CKA ≈ 0.95 between them)
2. **{L2, L3, ..., L10}** — A massive block where CKA ≈ 0.98–1.00. These 9 layers encode *almost identical information structure*. This is remarkable — it means nearly 75% of the model's layers are representationally redundant.
3. **{L11}** — Output projection (CKA ≈ 0.00–0.04 with everything else). Completely different.

**L1 is a transition layer** — it has moderate CKA with both the {Emb, L0} cluster (~0.68) and the middle cluster (~0.79).

**What this means for pruning**: Layers 2–10 are almost interchangeable. In theory, you could remove several of them and the model would still have nearly the same internal representation. This will be tested in weeks 9–10 when we actually remove layers and measure the performance impact.

---

### 9.5 Combined Summary

![Combined BI + Residual Norms](experiments/figures/combined_summary_gpt2_20260718_144732.png)

---

## 10. Codebase Guide

### Repository Structure

```
Redunformer/
├── configs/
│   ├── baseline.json                # Config for baseline evaluation
│   └── measurement.json             # Config for redundancy measurement
├── experiments/
│   ├── baseline_gpt2_*.json         # Baseline results
│   ├── measurement_gpt2_*.json      # Measurement results
│   └── figures/                     # Generated plots (PNG)
├── scripts/
│   ├── run_baseline.py              # Weeks 1–2: baseline evaluation
│   └── run_measurement.py           # Weeks 5–8: redundancy measurement
├── src/
│   ├── redundancy/
│   │   ├── models.py                # Load models from HuggingFace
│   │   ├── data.py                  # Load datasets + sliding windows
│   │   ├── eval.py                  # Perplexity computation
│   │   ├── metrics.py               # BI, CKA, cosine sim, residual norms
│   │   └── plotting.py              # Charts and heatmaps
│   └── utils/
│       └── __init__.py              # Config, saving, printing helpers
├── pyproject.toml                   # Python project config + dependencies
├── dockerfile                       # Docker container for reproducibility
├── WALKTHROUGH.md                   # Complete project walkthrough (start here)
├── DOCUMENTATION.md                 # Technical API reference
├── README.md                        # Quick start guide
├── Group_Proposal_Block_Level.pdf   # Our group proposal
└── LLM_proj_seminar.pdf             # Seminar description
```

### Key Dependencies

| Package | What it does |
|---------|-------------|
| `torch` (PyTorch) | The deep learning framework — does all the math on GPU |
| `transformers` | HuggingFace library to download and run pre-trained models |
| `datasets` | HuggingFace library to download datasets like WikiText-2 |
| `lm-eval` | Standardized benchmarks (HellaSwag, etc.) |
| `matplotlib` / `seaborn` | Plotting libraries |
| `numpy` / `scipy` / `scikit-learn` | Numerical computing |

### Branches

| Branch | Purpose |
|--------|---------|
| **`Block`** ← you are here | Our group's work (block/layer-level redundancy) |
| `Weight` | Weight-level pruning (another group) |
| `Tile` | Tile/block-sparse pruning (another group) |
| `Neuron` | Neuron-level pruning (another group) |
| `attn_head` | Attention-head pruning (another group) |
| `main` | Shared base (just the initial commit) |

---

## 11. How to Run Everything

### First-Time Setup

```bash
# 1. Clone the repo and switch to our branch
git clone <repo-url>
git checkout Block

# 2. Install dependencies (requires Python >= 3.12 and uv)
uv sync
```


### Run the Baseline (Weeks 1–2)

```bash
# Quick run (perplexity only, ~2 min)
uv run python scripts/run_baseline.py --skip-lm-eval

# Full run (perplexity + HellaSwag benchmark)
uv run python scripts/run_baseline.py --config configs/baseline.json
```

Output: `experiments/baseline_gpt2_<timestamp>.json`

### Run the Redundancy Measurement (Weeks 5–8)

```bash
# Full measurement (100 windows, ~30 seconds on Apple Silicon)
uv run python scripts/run_measurement.py --config configs/measurement.json

# Quick test (10 windows, skip CKA, ~5 seconds)
uv run python scripts/run_measurement.py --max-windows 10 --skip-cka
```

Output:
- `experiments/measurement_gpt2_<timestamp>.json` — all numeric results
- `experiments/figures/bi_scores_*.png` — Block Influence bar chart
- `experiments/figures/residual_norms_*.png` — Residual norm bar chart
- `experiments/figures/cosine_heatmap_*.png` — Cosine similarity heatmap
- `experiments/figures/cka_heatmap_*.png` — Linear CKA heatmap
- `experiments/figures/combined_summary_*.png` — BI + norms side-by-side

### CLI Options for `run_measurement.py`

| Flag | Default | Description |
|------|---------|-------------|
| `--config` | None | Path to JSON config file |
| `--model` | `gpt2` | HuggingFace model name |
| `--max-windows` | 100 | Number of calibration windows (more = more stable but slower) |
| `--max-length` | 1024 | Context window size |
| `--stride` | 512 | Sliding window step size |
| `--skip-cka` | False | Skip CKA computation (faster) |
| `--device` | auto | Force a device (`cuda`, `mps`, `cpu`) |
| `--seed` | 42 | Random seed for reproducibility |

---

## What's Next (Weeks 9–10)

The measurement phase told us **which layers are redundant**. The next phase will test whether we can actually **remove them**:

1. **One-shot layer removal** — Delete the k most redundant blocks (lowest BI), re-evaluate perplexity
2. **Random baseline** — Delete k random blocks for comparison
3. **Performance curve** — Plot perplexity vs. number of removed layers

This will answer the key question: **does measured redundancy translate to actual removability?**
