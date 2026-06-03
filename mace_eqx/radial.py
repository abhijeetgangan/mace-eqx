from collections.abc import Callable

import cuequivariance_jax as cuex
import jax.numpy as jnp
from cuequivariance import Irrep
from jax import Array


def radial_basis(
    r: Array,
    r_max: float,
    num_basis: int,
    p: int = 5,
) -> Array:  # scalar -> [num_basis]
    """Bessel radial basis with polynomial envelope cutoff."""
    u = r / r_max  # scalar
    up = jnp.power(u, p)  # scalar
    envelope = (  # scalar
        1.0 - 0.5 * (p + 1) * (p + 2) * up + p * (p + 2) * up * u - 0.5 * p * (p + 1) * up * u * u
    )
    envelope = jnp.where(r < r_max, envelope, 0.0)  # scalar

    ns = jnp.arange(1, num_basis + 1, dtype=r.dtype)  # [num_basis]
    bessel = (  # [num_basis]
        jnp.sqrt(2.0 / r_max) * jnp.pi * ns / r_max * jnp.sinc(ns * r[..., None] / r_max)
    )
    return bessel * envelope[..., None]  # [num_basis]


def scalar_activation(x: dict[Irrep, Array], act: Callable) -> dict[Irrep, Array]:
    """Apply an activation to scalar irreps only; non-scalar irreps pass through unchanged."""
    normalized_act: Callable[[Array], Array] = cuex.normalize_function(act)  # ty: ignore[invalid-assignment]
    return {ir: normalized_act(v) if ir.is_scalar() else v for ir, v in x.items()}
