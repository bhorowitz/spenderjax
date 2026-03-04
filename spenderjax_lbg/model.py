from __future__ import annotations

from dataclasses import dataclass

import flax.linen as nn
import jax.numpy as jnp


class MlpAutoencoder(nn.Module):
    nlam: int
    latent_dim: int = 10
    hidden: tuple[int, ...] = (512, 256)

    @nn.compact
    def __call__(self, flux: jnp.ndarray, z: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        x = jnp.concatenate([flux, z[:, None]], axis=1)
        h = x
        for width in self.hidden:
            h = nn.Dense(width)(h)
            h = nn.gelu(h)
        latent = nn.Dense(self.latent_dim)(h)

        h = jnp.concatenate([latent, z[:, None]], axis=1)
        for width in self.hidden[::-1]:
            h = nn.Dense(width)(h)
            h = nn.gelu(h)
        recon = nn.Dense(self.nlam)(h)
        return recon, latent


@dataclass(frozen=True)
class TrainConfig:
    latent_dim: int = 10
    hidden: tuple[int, ...] = (512, 256)
    learning_rate: float = 3e-4
    grad_clip_norm: float = 1.0
    batch_size: int = 64
    epochs: int = 8
    random_mask_frac: float = 0.1
    smooth_lambda: float = 1e-3
    similarity_lambda: float = 0.0
    variance_lambda: float = 0.0
    covariance_lambda: float = 0.0
    seed: int = 0
