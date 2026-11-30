"""Training-free latent-statistics transfer baseline.

This is an experimental baseline, not a trained speaker-identity model.
It transfers channel-wise latent statistics from a reference utterance to
a source utterance while retaining the source latent sequence and duration.
"""

from __future__ import annotations

import torch


def transfer_latent_statistics(
    source: torch.Tensor,
    reference: torch.Tensor,
    strength: float = 0.35,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Transfer reference channel statistics to source latents.

    Args:
        source: Source quantized latents shaped (batch, time, channels).
        reference: Reference quantized latents shaped (batch, time, channels).
        strength: Blend factor in [0, 1]. 0 returns source unchanged.
        eps: Numerical stability constant.

    Returns:
        Latents with the same shape as source.

    Notes:
        This simple AdaIN-like transform is intended to test whether
        AudioDec's latent space exposes useful speaker/style information.
        It does not guarantee speaker identity conversion and may affect
        phonetic content; evaluate intelligibility and similarity separately.
    """
    if source.ndim != 3 or reference.ndim != 3:
        raise ValueError("source and reference must have shape (B, T, C)")
    if source.shape[0] != reference.shape[0]:
        raise ValueError("source and reference batch sizes must match")
    if source.shape[-1] != reference.shape[-1]:
        raise ValueError("source and reference latent channel dimensions must match")
    if not 0.0 <= strength <= 1.0:
        raise ValueError("strength must be between 0 and 1")
    if eps <= 0:
        raise ValueError("eps must be positive")
    if source.shape[1] < 1 or reference.shape[1] < 1:
        raise ValueError("latent sequences must contain at least one frame")

    if strength == 0.0:
        return source

    src_mean = source.mean(dim=1, keepdim=True)
    ref_mean = reference.mean(dim=1, keepdim=True)
    src_std = source.var(dim=1, keepdim=True, unbiased=False).add(eps).sqrt()
    ref_std = reference.var(dim=1, keepdim=True, unbiased=False).add(eps).sqrt()

    transferred = (source - src_mean) / src_std * ref_std + ref_mean
    return torch.lerp(source, transferred, strength)
