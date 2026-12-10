"""Flat torus T^d manifold geometry operations (JAX/JIT compatible).

Represents the flat torus on [0, 2pi)^d, isometric to the product of 1-D spheres.
Uses atan2-based log map following FMOGG (Chen & Lipman 2024).
"""

import jax
import jax.numpy as jnp


def projx(x):
    """Project onto the flat torus [0, 2pi)^d.

    Args:
        x: Points in R^d, shape (..., d).

    Returns:
        Points in [0, 2pi)^d.
    """
    return x % (2 * jnp.pi)


def proju(x, v):
    """Project vector onto tangent space at x on the flat torus.

    The flat torus has a trivial tangent bundle, so this is the identity.

    Args:
        x: Base points on torus, shape (..., d).
        v: Vectors, shape (..., d).

    Returns:
        v unchanged.
    """
    return v


def exp_map(x, v):
    """Exponential map on the flat torus.

    Args:
        x: Base points on torus, shape (..., d).
        v: Tangent vectors, shape (..., d).

    Returns:
        Points on torus [0, 2pi)^d.
    """
    return (x + v) % (2 * jnp.pi)


def log_map(x, y):
    """Logarithmic map on the flat torus.

    Uses atan2 to select the shortest path (following FMOGG).

    Args:
        x: Base points on torus, shape (..., d).
        y: Target points on torus, shape (..., d).

    Returns:
        Tangent vectors at x pointing toward y via shortest path.
    """
    return jnp.arctan2(jnp.sin(y - x), jnp.cos(y - x))


def dist(x, y):
    """Geodesic distance on the flat torus.

    Args:
        x: Points on torus, shape (..., d).
        y: Points on torus, shape (..., d).

    Returns:
        Geodesic distances, shape (...,).
    """
    return jnp.linalg.norm(log_map(x, y), axis=-1)


def pairwise_squared_geodesic_cost_matrix(source, target):
    """Build pairwise squared geodesic costs on the flat torus.

    This computes ``sum_k wrap(target[j, k] - source[i, k]) ** 2`` without
    materializing the high-dimensional ``(N, M, d)`` difference tensor. The
    scan keeps only ``(N, M)`` buffers, which is essential for high-dimensional
    evaluation such as ``N=2000, d=1024``.

    Args:
        source: Source points on ``[0, 2pi)^d``, shape ``(N, d)``.
        target: Target points on ``[0, 2pi)^d``, shape ``(M, d)``.

    Returns:
        Pairwise squared geodesic cost matrix, shape ``(N, M)``.
    """
    source = jnp.asarray(source)
    target = jnp.asarray(target)
    if source.ndim != 2 or target.ndim != 2:
        raise ValueError(
            "pairwise_squared_geodesic_cost_matrix expects 2D arrays, "
            f"got source.ndim={source.ndim}, target.ndim={target.ndim}"
        )
    if source.shape[-1] != target.shape[-1]:
        raise ValueError(
            "source and target dimensions must match, "
            f"got {source.shape[-1]} and {target.shape[-1]}"
        )

    dtype = jnp.result_type(source, target)
    source = source.astype(dtype)
    target = target.astype(dtype)
    source_t = source.T
    target_t = target.T
    init = jnp.zeros((source.shape[0], target.shape[0]), dtype=dtype)
    pi = jnp.asarray(jnp.pi, dtype=dtype)
    two_pi = jnp.asarray(2.0 * jnp.pi, dtype=dtype)

    def body(acc, coord_pair):
        source_coord, target_coord = coord_pair
        delta = target_coord[None, :] - source_coord[:, None]
        wrapped = jnp.mod(delta + pi, two_pi) - pi
        return acc + wrapped ** 2, None

    cost_matrix, _ = jax.lax.scan(body, init, (source_t, target_t))
    return cost_matrix
