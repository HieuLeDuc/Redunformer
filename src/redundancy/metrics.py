"""Block / layer-level redundancy metrics.

Implements the three measurement methods from the Group Proposal:
  1. Block Influence (BI) — Men et al. (2024), ShortGPT
  2. Linear CKA — Kornblith et al. (2019)
  3. Cosine similarity matrix and residual-update norms
"""

import torch
import numpy as np


@torch.no_grad()
def extract_hidden_states(
    model,
    input_ids: torch.Tensor,
    device: torch.device,
    max_windows: int | None = None,
) -> list[torch.Tensor]:
    """Run forward passes and collect per-layer hidden states.

    Args:
        model: A HuggingFace causal LM.
        input_ids: (n_windows, seq_len) token tensor from prepare_encodings().
        device: Torch device.
        max_windows: Cap on windows to process (None = use all).

    Returns:
        List of (L+1) tensors, each shaped (total_tokens, d_model).
        Index 0 = embedding output, index i = output of transformer block i.
    """
    n_windows = input_ids.size(0)
    if max_windows is not None:
        n_windows = min(n_windows, max_windows)

    all_hidden: list[list[torch.Tensor]] = []

    for i in range(n_windows):
        ids = input_ids[i : i + 1].to(device)
        outputs = model(ids, output_hidden_states=True)
        for layer_idx, hs in enumerate(outputs.hidden_states):
            if len(all_hidden) <= layer_idx:
                all_hidden.append([])
            all_hidden[layer_idx].append(hs.squeeze(0).cpu())

        if (i + 1) % 20 == 0 or (i + 1) == n_windows:
            print(f"  [{i + 1}/{n_windows}] hidden states extracted")

    stacked = [torch.cat(layer_list, dim=0) for layer_list in all_hidden]
    print(f"  {len(stacked)} layer representations, {stacked[0].size(0)} tokens each")
    return stacked


def compute_block_influence(hidden_states: list[torch.Tensor]) -> list[float]:
    """Compute Block Influence for each transformer block.

    BI_i = 1 - E_t[cos(X_i,t, X_{i+1},t)]

    where X_i is the hidden state entering block i and X_{i+1} is the output.
    Low BI → the block barely changes the representation → redundant.

    Args:
        hidden_states: List of (L+1) tensors from extract_hidden_states().

    Returns:
        List of L float BI scores, one per transformer block.
    """
    n_layers = len(hidden_states) - 1
    bi_scores = []

    for i in range(n_layers):
        x_in = hidden_states[i].float()
        x_out = hidden_states[i + 1].float()
        cos_sim = torch.nn.functional.cosine_similarity(x_in, x_out, dim=-1)
        bi = 1.0 - cos_sim.mean().item()
        bi_scores.append(bi)

    return bi_scores


def compute_residual_norms(hidden_states: list[torch.Tensor]) -> list[float]:
    """Compute mean L2 norm of the residual update per block.

    norm_i = E_t[‖X_{i+1,t} - X_{i,t}‖₂]

    Cross-check for BI: blocks with low BI should also have small residual norms.

    Args:
        hidden_states: List of (L+1) tensors from extract_hidden_states().

    Returns:
        List of L float norms, one per transformer block.
    """
    n_layers = len(hidden_states) - 1
    norms = []

    for i in range(n_layers):
        diff = hidden_states[i + 1].float() - hidden_states[i].float()
        per_token_norm = torch.norm(diff, dim=-1)
        norms.append(per_token_norm.mean().item())

    return norms


def compute_cosine_similarity_matrix(
    hidden_states: list[torch.Tensor],
    max_tokens: int = 4096,
) -> np.ndarray:
    """Compute pairwise average cosine similarity between all layer pairs.

    Returns an (L+1) × (L+1) matrix where entry (i, j) is the mean cosine
    similarity between the hidden states of layer i and layer j, averaged
    across tokens.

    Args:
        hidden_states: List of (L+1) tensors from extract_hidden_states().
        max_tokens: Subsample tokens if total exceeds this (for memory).

    Returns:
        NumPy array of shape (L+1, L+1).
    """
    n_layers = len(hidden_states)
    n_tokens = hidden_states[0].size(0)

    if n_tokens > max_tokens:
        idx = torch.randperm(n_tokens)[:max_tokens]
        states = [hs[idx].float() for hs in hidden_states]
    else:
        states = [hs.float() for hs in hidden_states]

    normed = [s / (s.norm(dim=-1, keepdim=True) + 1e-8) for s in states]

    sim_matrix = np.zeros((n_layers, n_layers))
    for i in range(n_layers):
        for j in range(i, n_layers):
            cos = (normed[i] * normed[j]).sum(dim=-1).mean().item()
            sim_matrix[i, j] = cos
            sim_matrix[j, i] = cos

    return sim_matrix


def _linear_cka_pair(x: torch.Tensor, y: torch.Tensor) -> float:
    """Compute linear CKA between two representation matrices.

    CKA(X, Y) = ‖Y^T X‖_F² / (‖X^T X‖_F · ‖Y^T Y‖_F)

    Args:
        x: (n_tokens, d_model) — centered.
        y: (n_tokens, d_model) — centered.

    Returns:
        CKA similarity score in [0, 1].
    """
    yx = y.T @ x
    numerator = (yx * yx).sum().item()

    xx = x.T @ x
    yy = y.T @ y
    denom = ((xx * xx).sum().item() ** 0.5) * ((yy * yy).sum().item() ** 0.5)

    if denom < 1e-12:
        return 0.0
    return numerator / denom


def compute_linear_cka(
    hidden_states: list[torch.Tensor],
    max_tokens: int = 4096,
) -> np.ndarray:
    """Compute pairwise linear CKA between all layer representations.

    Linear CKA (Kornblith et al., 2019) is a more principled measure of
    representation similarity than cosine similarity.  It is invariant to
    orthogonal transformations and isotropic scaling.

    Args:
        hidden_states: List of (L+1) tensors from extract_hidden_states().
        max_tokens: Subsample tokens if total exceeds this (for memory).

    Returns:
        NumPy array of shape (L+1, L+1).
    """
    n_layers = len(hidden_states)
    n_tokens = hidden_states[0].size(0)

    # Subsample if needed
    if n_tokens > max_tokens:
        idx = torch.randperm(n_tokens)[:max_tokens]
        states = [hs[idx].float() for hs in hidden_states]
    else:
        states = [hs.float() for hs in hidden_states]

    centered = [s - s.mean(dim=0, keepdim=True) for s in states]

    cka_matrix = np.zeros((n_layers, n_layers))
    for i in range(n_layers):
        for j in range(i, n_layers):
            cka = _linear_cka_pair(centered[i], centered[j])
            cka_matrix[i, j] = cka
            cka_matrix[j, i] = cka

        if (i + 1) % 4 == 0 or (i + 1) == n_layers:
            print(f"  CKA row [{i + 1}/{n_layers}] done")

    return cka_matrix
