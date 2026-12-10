"""Frozen shell sampler for the historical Table 6 replay (p=0.5, cap=64)."""
import jax
import jax.numpy as jnp


def _row_gcd(values: jnp.ndarray) -> jnp.ndarray:
    """行ごとの gcd を計算する."""
    abs_values = jnp.abs(values)
    gcds = abs_values[:, 0]
    for col in range(1, abs_values.shape[1]):
        gcds = jnp.gcd(gcds, abs_values[:, col])
    return jnp.where(gcds == 0, 1, gcds).astype(jnp.int32)


def _canonicalize_sparse_character_coeffs(
    indices: jnp.ndarray,
    coeffs: jnp.ndarray,
    dim: int,
) -> jnp.ndarray:
    """±同値類の代表を固定するため、最小 active index の係数を正に揃える."""
    active = coeffs != 0
    min_active_index = jnp.where(active, indices, dim)
    min_active_pos = jnp.argmin(min_active_index, axis=1)
    min_active_coeff = jnp.take_along_axis(coeffs, min_active_pos[:, None], axis=1)
    canonical_multiplier = jnp.where(min_active_coeff < 0, -1, 1).astype(jnp.int32)
    return (coeffs * canonical_multiplier).astype(jnp.int32)


def sample_replay_characters(
    key: jax.Array,
    n_directions: int,
    dim: int,
    shell_p: float | jnp.ndarray,
    radius_cap: int,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Approximate the ideal iid geometric-shell law with a finite radius cap.

    The ideal law draws an L1 radius geometrically and is uniform over
    primitive character classes on that shell.  This JAX implementation clips
    the radius to ``radius_cap`` and uses bounded rejection to obtain a
    primitive representative.  The cap is an explicit implementation
    parameter; it is not part of the population metricity statement.
    """
    if dim < 1:
        raise ValueError("torus dimension must be positive")
    if radius_cap < 1:
        raise ValueError("shell radius cap must be positive")
    if dim == 1:
        return (
            jnp.zeros((n_directions, 1), dtype=jnp.int32),
            jnp.ones((n_directions, 1), dtype=jnp.int32),
        )
    component_cap = min(int(radius_cap), int(dim))
    shell_p = jnp.asarray(shell_p, dtype=jnp.float32)
    radius_key, draw_key = jax.random.split(key)
    radii = jnp.clip(
        jax.random.geometric(radius_key, p=shell_p, shape=(n_directions,)),
        1,
        radius_cap,
    ).astype(jnp.int32)
    support_sizes = jnp.arange(1, component_cap + 1, dtype=jnp.float32)[None, :]

    def log_comb(n: jnp.ndarray, k: jnp.ndarray) -> jnp.ndarray:
        return (
            jax.lax.lgamma(n + 1.0)
            - jax.lax.lgamma(k + 1.0)
            - jax.lax.lgamma(n - k + 1.0)
        )

    def draw_on_shell(subkey: jax.Array) -> tuple[jnp.ndarray, jnp.ndarray]:
        key_size, key_support, key_cuts, key_sign = jax.random.split(subkey, 4)
        radius_values = radii.astype(jnp.float32)[:, None]
        valid_sizes = support_sizes <= jnp.minimum(float(dim), radius_values)
        logits = (
            log_comb(jnp.asarray(float(dim)), support_sizes)
            + log_comb(radius_values - 1.0, support_sizes - 1.0)
            + (support_sizes - 1.0) * jnp.log(2.0)
        )
        logits = jnp.where(valid_sizes, logits, -jnp.inf)
        support_size = (
            jax.random.categorical(key_size, logits, axis=1).astype(jnp.int32) + 1
        )

        support_scores = jax.random.uniform(key_support, (n_directions, dim))
        _, indices = jax.lax.top_k(support_scores, component_cap)

        if radius_cap == 1:
            magnitudes = jnp.ones((n_directions, 1), dtype=jnp.int32)
        else:
            cut_scores = jax.random.uniform(
                key_cuts, (n_directions, radius_cap - 1)
            )
            cut_positions = jnp.arange(1, radius_cap, dtype=jnp.int32)[None, :]
            cut_scores = jnp.where(cut_positions < radii[:, None], cut_scores, 2.0)
            cut_order = jnp.argsort(cut_scores, axis=1)
            cut_rank = jnp.argsort(cut_order, axis=1)
            selected_cuts = cut_rank < (support_size - 1)[:, None]
            segment = jnp.cumsum(
                jnp.concatenate(
                    [
                        jnp.zeros((n_directions, 1), dtype=jnp.int32),
                        selected_cuts.astype(jnp.int32),
                    ],
                    axis=1,
                ),
                axis=1,
            )
            units = jnp.arange(1, radius_cap + 1, dtype=jnp.int32)[None, :]
            active_units = units <= radii[:, None]
            magnitudes = jnp.sum(
                jax.nn.one_hot(segment, component_cap, dtype=jnp.int32)
                * active_units[:, :, None],
                axis=1,
            )

        active = jnp.arange(component_cap)[None, :] < support_size[:, None]
        signs = jnp.where(
            jax.random.bernoulli(key_sign, 0.5, (n_directions, component_cap)),
            1,
            -1,
        ).astype(jnp.int32)
        coeffs = jnp.where(active, magnitudes * signs, 0).astype(jnp.int32)
        coeffs = _canonicalize_sparse_character_coeffs(indices, coeffs, dim)
        return indices.astype(jnp.int32), coeffs

    initial_indices = jnp.tile(
        jnp.arange(component_cap, dtype=jnp.int32), (n_directions, 1)
    )
    initial_coeffs = jnp.zeros((n_directions, component_cap), dtype=jnp.int32)
    accepted = jnp.zeros(n_directions, dtype=bool)

    def rejection_step(attempt, state):
        indices, coeffs, accepted_rows = state
        candidate_indices, candidate_coeffs = draw_on_shell(
            jax.random.fold_in(draw_key, attempt)
        )
        primitive = _row_gcd(candidate_coeffs) == 1
        take = (~accepted_rows) & primitive
        indices = jnp.where(take[:, None], candidate_indices, indices)
        coeffs = jnp.where(take[:, None], candidate_coeffs, coeffs)
        return indices, coeffs, accepted_rows | primitive

    def keep_rejecting(state):
        attempt, _, _, accepted_rows = state
        return (attempt < 64) & (~jnp.all(accepted_rows))

    def reject_until_accepted(state):
        attempt, indices, coeffs, accepted_rows = state
        indices, coeffs, accepted_rows = rejection_step(
            attempt, (indices, coeffs, accepted_rows)
        )
        return attempt + 1, indices, coeffs, accepted_rows

    # Further draws cannot change any row once all rows have been accepted.
    _, indices, coeffs, accepted = jax.lax.while_loop(
        keep_rejecting,
        reject_until_accepted,
        (jnp.int32(0), initial_indices, initial_coeffs, accepted),
    )
    fallback = jnp.zeros_like(coeffs).at[:, 0].set(1)
    coeffs = jnp.where(accepted[:, None], coeffs, fallback)
    return indices.astype(jnp.int32), coeffs.astype(jnp.int32)
