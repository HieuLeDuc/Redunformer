# Redunformer

**Project Seminar: Redundancy in Large Language Models — SS 2026**
**Group 9: Block / Layer-level Redundancy**


## Setup

```bash
# Requires Python >= 3.12 and uv
uv sync
```

## Running

### Baseline Evaluation (Weeks 1–2)

```bash
# Perplexity only (fast)
uv run python scripts/run_baseline.py --skip-lm-eval

# Full baseline (perplexity + HellaSwag via lm-eval-harness)
uv run python scripts/run_baseline.py --config configs/baseline.json
```

### Redundancy Measurement (Weeks 5–8)

```bash
# Full measurement (BI + CKA + cosine sim + residual norms, ~30s)
uv run python scripts/run_measurement.py --config configs/measurement.json

# Quick test (10 windows, skip CKA, ~5s)
uv run python scripts/run_measurement.py --max-windows 10 --skip-cka
```

Results are saved as JSON in `experiments/`, plots in `experiments/figures/`.

## Current Results

| Metric | Value |
|--------|-------|
| Baseline perplexity | **25.18** |
| Most redundant layer | **Layer 4** (BI = 0.029) |
| Most important layer | **Layer 0** (BI = 0.819) |
| Redundant layer cluster | Layers 2–10 (CKA ≈ 0.98–1.00) |

## Structure

```
├── configs/
│   ├── baseline.json                # Baseline evaluation config
│   └── measurement.json             # Redundancy measurement config
├── experiments/                     # Result JSONs + figures/
├── scripts/
│   ├── run_baseline.py              # Weeks 1–2: baseline evaluation
│   └── run_measurement.py           # Weeks 5–8: redundancy measurement
├── src/
│   ├── redundancy/
│   │   ├── models.py                # Model loading + device selection
│   │   ├── data.py                  # WikiText-2 + sliding-window tokenisation
│   │   ├── eval.py                  # Perplexity + lm-eval wrapper
│   │   ├── metrics.py               # BI, CKA, cosine sim, residual norms
│   │   └── plotting.py              # Charts and heatmaps
│   └── utils/                       # Config, saving, printing helpers
├── WALKTHROUGH.md                   # Complete project walkthrough (start here!)
├── DOCUMENTATION.md                 # Technical API reference
└── dockerfile                       # Docker support
```

## Model & Dataset

- **Model**: GPT-2 (124M params, 12 layers)
- **Dataset**: WikiText-2 (raw, test split)
- **Metrics**: Perplexity (sliding-window), HellaSwag (lm-eval-harness), Block Influence, Linear CKA

## References

- Men et al. (2024), *ShortGPT: Layers in LLMs are More Redundant Than You Expect*, [arXiv:2403.03853](https://arxiv.org/abs/2403.03853)
- Fan et al. (2019), *Reducing Transformer Depth on Demand with Structured Dropout*, [arXiv:1909.11556](https://arxiv.org/abs/1909.11556)
- Kornblith et al. (2019), *Similarity of Neural Network Representations Revisited*, [arXiv:1905.00414](https://arxiv.org/abs/1905.00414)

