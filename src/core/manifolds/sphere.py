"""S^2 sphere manifold geometry operations (JAX/JIT compatible)."""

import jax.numpy as jnp


def projx(x):
    """Project onto S^2 by normalization.

    Args:
        x: Points in R^3, shape (..., 3).

    Returns:
        Unit-normalized points on S^2.
    """
    return x / jnp.linalg.norm(x, axis=-1, keepdims=True)


def proju(x, v):
    """Project vector v onto the tangent space at x on S^2.

    Args:
        x: Base points on S^2, shape (..., 3).
        v: Vectors in R^3, shape (..., 3).

    Returns:
        Tangent vectors at x (orthogonal to x).
    """
    return v - jnp.sum(v * x, axis=-1, keepdims=True) * x


def exp_map(x, v):
    """Exponential map on S^2.

    Maps tangent vector v at x to a point on S^2.

    Args:
        x: Base points on S^2, shape (..., 3).
        v: Tangent vectors at x, shape (..., 3).

    Returns:
        Points on S^2.
    """
    norm_v = jnp.linalg.norm(v, axis=-1, keepdims=True)
    safe_norm = jnp.maximum(norm_v, 1e-15)
    return x * jnp.cos(norm_v) + (v / safe_norm) * jnp.sin(norm_v)


def log_map(x, y):
    """Logarithmic map on S^2.

    Maps point y to a tangent vector at x.

    Args:
        x: Base points on S^2, shape (..., 3).
        y: Target points on S^2, shape (..., 3).

    Returns:
        Tangent vectors at x pointing toward y.
    """
    dot = jnp.clip(jnp.sum(x * y, axis=-1, keepdims=True), -1.0, 1.0)
    y_perp = y - dot * x
    y_perp_norm = jnp.linalg.norm(y_perp, axis=-1, keepdims=True)
    safe_norm = jnp.maximum(y_perp_norm, 1e-15)
    theta = jnp.arccos(dot)
    return (y_perp / safe_norm) * theta


def dist(x, y):
    """Geodesic distance on S^2.

    Args:
        x: Points on S^2, shape (..., 3).
        y: Points on S^2, shape (..., 3).

    Returns:
        Geodesic distances, shape (...,).
    """
    return jnp.arccos(jnp.clip(jnp.sum(x * y, axis=-1), -1.0, 1.0))
