# Codebase Documentation

## Overview

This project studies **block/layer-level redundancy** in **GPT-2** as part of the Redundancy in LLMs seminar (SS 2026). It includes two pipelines:

1. **Baseline pipeline** (Weeks 1–2) — Evaluates GPT-2 on WikiText-2, computing perplexity and optional lm-eval benchmarks.
2. **Measurement pipeline** (Weeks 5–8) — Extracts hidden states and computes four redundancy metrics: Block Influence (BI), linear CKA, cosine similarity, and residual-update norms. Generates heatmaps and bar charts.


---

## Pipeline Flows

### Baseline Pipeline (`run_baseline.py`)

```
run_baseline.py
  │
  ├─ utils.build_config()           → merge JSON config + CLI args
  ├─ models.load_model()            → GPT-2 model + tokenizer on best device
  ├─ data.load_wikitext()           → WikiText-2 test split
  ├─ data.prepare_encodings()       → sliding-window token chunks
  ├─ eval.compute_perplexity()      → perplexity score
  ├─ eval.run_lm_eval()             → (optional) HellaSwag accuracy
  ├─ utils.build_result_dict()      → structured results dict
  ├─ utils.save_results()           → experiments/baseline_gpt2_<timestamp>.json
  └─ utils.print_summary()          → final summary to stdout
```

### Measurement Pipeline (`run_measurement.py`)

```
run_measurement.py
  │
  ├─ build_measurement_config()          → merge JSON config + CLI args
  ├─ models.load_model()                 → GPT-2 model + tokenizer on best device
  ├─ data.load_wikitext()                → WikiText-2 test split
  ├─ data.prepare_encodings()            → sliding-window token chunks
  ├─ metrics.extract_hidden_states()     → (L+1) hidden state tensors
  ├─ metrics.compute_block_influence()   → per-layer BI scores
  ├─ metrics.compute_residual_norms()    → per-layer residual norms
  ├─ metrics.compute_cosine_similarity_matrix() → (L+1)×(L+1) cosine sim matrix
  ├─ metrics.compute_linear_cka()        → (L+1)×(L+1) CKA matrix (optional)
  ├─ plotting.plot_block_influence()     → BI bar chart
  ├─ plotting.plot_residual_norms()      → residual norm bar chart
  ├─ plotting.plot_similarity_heatmap()  → cosine + CKA heatmaps
  ├─ plotting.plot_combined_summary()    → side-by-side BI + norms
  └─ save results JSON                   → experiments/measurement_<model>_<timestamp>.json
```

---

## Module Reference

### `src/redundancy/models.py`

| Function | Signature | Description |
|----------|-----------|-------------|
| `get_device` | `(device: str \| None) → torch.device` | Picks the best available device. Priority: user-specified → CUDA → MPS → CPU. |
| `load_model` | `(model_name, device, dtype) → (model, tokenizer)` | Downloads the model and tokenizer from HuggingFace, moves to device, sets eval mode. Defaults to `gpt2` with `float16` on GPU/MPS and `float32` on CPU. |

**Where is GPT-2 stored?** The model weights are **not** kept in this repository. When `load_model("gpt2")` runs for the first time, HuggingFace Transformers downloads the weights (~525 MB) from the Hub and caches them at `~/.cache/huggingface/hub/models--gpt2/`. Every subsequent run loads directly from that cache — no re-download needed. This keeps the git repo lightweight.

---

### `src/redundancy/data.py`

| Function | Signature | Description |
|----------|-----------|-------------|
| `load_wikitext` | `(split) → Dataset` | Loads `Salesforce/wikitext` (`wikitext-2-raw-v1`) from HuggingFace Hub. |
| `prepare_encodings` | `(dataset, tokenizer, max_length, stride) → Tensor` | Joins all text, tokenises it into one long sequence, then slices it into overlapping windows of `max_length` tokens with a step of `stride`. Returns a `(n_windows, max_length)` tensor. |

**Why sliding windows?** GPT-2 has a fixed context of 1024 tokens. To evaluate on a longer text, we slide a window across the full token sequence. Overlapping regions give the model context, but we only score the *non-overlapping* tokens to avoid counting any token twice.

---

### `src/redundancy/eval.py`

| Function | Signature | Description |
|----------|-----------|-------------|
| `compute_perplexity` | `(model, input_ids, device, stride) → float` | Iterates over all sliding windows, runs a forward pass on each, computes cross-entropy loss on the non-overlapping portion, and returns `exp(avg_loss)`. Prints progress every 50 windows. |
| `run_lm_eval` | `(model_name, tasks, device, batch_size) → dict` | Calls `lm_eval.simple_evaluate` with the `"hf"` backend. Returns the full results dict. Used for standardised benchmarks like HellaSwag. |

**Perplexity scoring detail:** For window `i > 0`, only the last `stride` tokens are scored (the earlier tokens are overlap from the previous window). For window `i = 0`, all tokens are scored. This follows the [HuggingFace perplexity guide](https://huggingface.co/docs/transformers/perplexity).

---

### `src/redundancy/metrics.py`

| Function | Signature | Description |
|----------|-----------|-------------|
| `extract_hidden_states` | `(model, input_ids, device, max_windows) → list[Tensor]` | Runs forward passes with `output_hidden_states=True` and collects (L+1) hidden-state tensors (embedding + each block output). Each tensor has shape `(total_tokens, d_model)`. |
| `compute_block_influence` | `(hidden_states) → list[float]` | Block Influence from ShortGPT (Men et al., 2024): `BI_i = 1 − mean(cos(H_i, H_{i+1}))`. Low BI = redundant. Returns L scores. |
| `compute_residual_norms` | `(hidden_states) → list[float]` | Mean L2 norm of the residual update per block: `mean(‖H_{i+1} − H_i‖₂)`. Cross-check for BI. Returns L scores. |
| `compute_cosine_similarity_matrix` | `(hidden_states, max_tokens) → ndarray` | Pairwise average cosine similarity between all layer pairs. Returns `(L+1) × (L+1)` matrix. Subsamples tokens if they exceed `max_tokens`. |
| `compute_linear_cka` | `(hidden_states, max_tokens) → ndarray` | Linear CKA (Kornblith et al., 2019): `‖Y^T X‖²_F / (‖X^T X‖_F · ‖Y^T Y‖_F)`. Invariant to orthogonal transforms. Returns `(L+1) × (L+1)` matrix. |

**Why no custom hooks?** GPT-2 natively supports `output_hidden_states=True`, which returns all (L+1) hidden states from a single forward pass. This avoids the complexity of register-hook-based extraction.

---

### `src/redundancy/plotting.py`

| Function | Signature | Description |
|----------|-----------|-------------|
| `plot_block_influence` | `(bi_scores, save_path, model_name) → Path` | Bar chart of BI scores across layers. Color-coded: warm red = important, cool blue = redundant. Annotates most/least redundant layers. |
| `plot_residual_norms` | `(norms, save_path, model_name) → Path` | Bar chart of residual-update norms. Color-coded by magnitude. |
| `plot_similarity_heatmap` | `(matrix, save_path, title, cmap, vmin, vmax) → Path` | Annotated heatmap for cosine similarity or CKA matrices. Uses seaborn. |
| `plot_combined_summary` | `(bi_scores, norms, save_path, model_name) → Path` | Side-by-side BI + residual norms for quick comparison. |

All plots are saved as PNG at 150 DPI with tight bounding boxes.

---

### `src/utils/__init__.py`

| Function | Description |
|----------|-------------|
| `load_json_config` | Loads a JSON config file and returns a dict. |
| `build_config` | Merges a JSON config file with CLI argument overrides. Hardcodes `model_name="gpt2"` and `dataset="wikitext-2-raw-v1"`. |
| `build_result_dict` | Builds a structured results dict with perplexity, config, device, and system info (platform, Python version, PyTorch version). |
| `save_results` | Writes the results dict to `experiments/baseline_gpt2_<timestamp>.json`. |
| `print_summary` | Prints a final summary block with model name, perplexity, and lm-eval scores. |

---

### `scripts/run_baseline.py`

| Function | Description |
|----------|-------------|
| `parse_args` | Defines CLI arguments: `--config`, `--max-length`, `--stride`, `--seed`, `--device`, `--skip-lm-eval`, `--output-dir`, `--batch-size`. |
| `main` | Orchestrates the full baseline pipeline: parse args → load model → load data → compute perplexity → (optional) lm-eval → save → print summary. |

---

### `scripts/run_measurement.py`

| Function | Description |
|----------|-------------|
| `parse_args` | Defines CLI arguments: `--config`, `--model`, `--max-length`, `--stride`, `--max-windows`, `--max-tokens-cka`, `--seed`, `--device`, `--output-dir`, `--skip-cka`. |
| `build_measurement_config` | Merges a JSON config file with CLI argument overrides. Supports `max_windows` and `max_tokens_cka` for controlling computation budget. |
| `main` | Orchestrates the measurement pipeline: parse args → load model → load data → extract hidden states → compute all metrics → generate plots → save JSON results → print summary with ranked layers. |

---

## Configuration

### `configs/baseline.json`

| Key | Default | Description |
|-----|---------|-------------|
| `model_name` | `"gpt2"` | HuggingFace model identifier |
| `dataset` | `"wikitext-2-raw-v1"` | WikiText-2 raw subset |
| `max_length` | `1024` | Context window size (tokens) |
| `stride` | `512` | Sliding window step size |
| `lm_eval_tasks` | `["hellaswag"]` | Benchmark tasks for lm-eval-harness |
| `batch_size` | `4` | Batch size for lm-eval |
| `seed` | `42` | Random seed |

### `configs/measurement.json`

| Key | Default | Description |
|-----|---------|-------------|
| `model_name` | `"gpt2"` | HuggingFace model identifier |
| `dataset` | `"wikitext-2-raw-v1"` | WikiText-2 raw subset |
| `max_length` | `1024` | Context window size (tokens) |
| `stride` | `512` | Sliding window step size |
| `max_windows` | `100` | Number of calibration windows for hidden-state extraction (more = stabler but slower) |
| `max_tokens_cka` | `4096` | Max tokens for CKA/cosine sim computation (subsampled if exceeded) |
| `seed` | `42` | Random seed |

---

## Output Formats

### Baseline Output

Each baseline run produces a JSON file in `experiments/`:

```json
{
  "timestamp": "2026-06-10T09:01:17+00:00",
  "model_name": "gpt2",
  "dataset": "wikitext-2-raw-v1",
  "max_length": 1024,
  "stride": 512,
  "seed": 42,
  "device": "mps",
  "system": {
    "platform": "macOS-...",
    "python": "3.12.13",
    "torch": "2.12.0"
  },
  "perplexity": 25.18,
  "lm_eval": null
}
```

When `--skip-lm-eval` is not set, `lm_eval` contains per-task metrics (e.g. `acc_norm` for HellaSwag).

### Measurement Output

Each measurement run produces a JSON file in `experiments/` and PNG plots in `experiments/figures/`:

```json
{
  "timestamp": "2026-07-18T12:47:32+00:00",
  "model_name": "gpt2",
  "dataset": "wikitext-2-raw-v1",
  "max_length": 1024,
  "stride": 512,
  "max_windows": 100,
  "seed": 42,
  "device": "mps",
  "system": { "platform": "...", "python": "3.12.13", "torch": "2.12.0" },
  "n_layers": 12,
  "block_influence": { "layer_0": 0.8192, "layer_1": 0.0312, "..." : "..." },
  "residual_norms": { "layer_0": 50.19, "layer_1": 15.50, "..." : "..." },
  "cosine_similarity_matrix": [ [1.0, 0.18, "..."], "..." ],
  "cka_matrix": [ [1.0, 0.95, "..."], "..." ]
}
```

Generated plots:
- `experiments/figures/bi_scores_<model>_<timestamp>.png` — Block Influence bar chart
- `experiments/figures/residual_norms_<model>_<timestamp>.png` — Residual norm bar chart
- `experiments/figures/cosine_heatmap_<model>_<timestamp>.png` — Cosine similarity heatmap
- `experiments/figures/cka_heatmap_<model>_<timestamp>.png` — Linear CKA heatmap
- `experiments/figures/combined_summary_<model>_<timestamp>.png` — BI + norms side-by-side

---

## Docker

```bash
docker build --network host -t gpt-container:gpt .
```