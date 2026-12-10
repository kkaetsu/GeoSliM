"""Sparse torus-character projections and original-space candidate costs."""
from functools import partial

import jax
import jax.numpy as jnp

from core.circular_ot import circular_1d_ot
from strategies.shared_matching import torus_pairwise_dist_sq


def _torus_ambient_cost_for_matching(
    source: jnp.ndarray,
    target: jnp.ndarray,
    matching: jnp.ndarray,
) -> jnp.ndarray:
    """1 matching のトーラス ambient 測地線コストを直接計算する."""
    matched_target = target[matching]
    return jnp.mean(torus_pairwise_dist_sq(source, matched_target))


def _project_sparse_torus_character(
    points: jnp.ndarray,
    indices: jnp.ndarray,
    coeffs: jnp.ndarray,
) -> jnp.ndarray:
    """1つの sparse character 射影 pi_m(x)=m・x mod 2pi を計算する."""
    selected = jnp.take(points, indices, axis=1)
    return jnp.mod(jnp.sum(selected * coeffs[None, :], axis=-1), 2 * jnp.pi)


def _solve_sparse_character_min_candidates(
    source: jnp.ndarray,
    target: jnp.ndarray,
    indices: jnp.ndarray,
    coeffs: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """各 sparse character で projection + circular OT + ambient cost をまとめて計算する."""

    def single_character(character_indices: jnp.ndarray, character_coeffs: jnp.ndarray):
        source_angles = _project_sparse_torus_character(source, character_indices, character_coeffs)
        target_angles = _project_sparse_torus_character(target, character_indices, character_coeffs)
        slice_cost, matching = circular_1d_ot(source_angles, target_angles)
        ambient_cost = _torus_ambient_cost_for_matching(source, target, matching)
        return slice_cost, matching, ambient_cost

    return jax.vmap(single_character)(indices, coeffs)
