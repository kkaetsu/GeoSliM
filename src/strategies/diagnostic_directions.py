"""Sparse sign directions used for the projected-angle solver diagnostic."""
import jax
import jax.numpy as jnp
from functools import partial


def _sample_uniform_support_indices(
    key: jax.Array,
    n_directions: int,
    dim: int,
    support_cap: int,
) -> jnp.ndarray:
    """各方向について、重複なし support index を高速にサンプルする.

    i.i.d. な random key を各座標に割り当て、上位 support_cap 個を選ぶ。
    連続分布の random key に対する top-k は、support 集合としては
    size-support_cap の一様な without-replacement sampling に一致する。
    full permutation を作らないので、現在の torus sampler ではこちらを使う。
    """
    scores = jax.random.uniform(
        key,
        shape=(n_directions, dim),
        minval=0.0,
        maxval=1.0,
    )
    _, indices = jax.lax.top_k(scores, support_cap)
    return indices.astype(jnp.int32)


def _sample_sparse_primitive_character_directions(
    key: jax.Array,
    n_directions: int,
    dim: int,
    max_support_size: int,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """疎な ±1 primitive character 方向をサンプルする.

    各方向は少数の座標だけを使う整数共ベクトルで、active 係数は ±1 のみ。
    そのため gcd は常に 1 であり primitive 条件を満たす。さらに ± 同値類の
    代表を固定するため、active 座標のうち最小 index の係数を +1 に揃える。

    Args:
        key: PRNGキー
        n_directions: character 方向数 L
        dim: トーラス次元 d
        max_support_size: 最大 active 座標数

    Returns:
        indices: (L, k) 各方向で参照する座標 index。k = min(max_support_size, dim)
        signs: (L, k) 各座標の係数。active は ±1、inactive は 0

    Notes:
        support は random-key + top-k により without-replacement で取る。
        full permutation を避けつつ、後続の character 射影では dense な
        (L, d) 行列を作らず選ばれた k 座標だけを使う。
    """
    support_cap = max(1, min(max_support_size, dim))
    key_idx, key_size, key_sign = jax.random.split(key, 3)
    indices = _sample_uniform_support_indices(
        key=key_idx,
        n_directions=n_directions,
        dim=dim,
        support_cap=support_cap,
    )

    support_sizes = jax.random.randint(
        key_size,
        shape=(n_directions,),
        minval=1,
        maxval=support_cap + 1,
    )
    positions = jnp.arange(support_cap)[None, :]
    active = positions < support_sizes[:, None]

    raw_signs = jnp.where(
        jax.random.bernoulli(key_sign, 0.5, shape=(n_directions, support_cap)),
        1,
        -1,
    ).astype(jnp.int32)
    signs = jnp.where(active, raw_signs, 0)

    min_active_index = jnp.where(active, indices, dim)
    min_active_pos = jnp.argmin(min_active_index, axis=1)
    min_active_sign = jnp.take_along_axis(
        signs,
        min_active_pos[:, None],
        axis=1,
    )
    canonical_multiplier = jnp.where(min_active_sign < 0, -1, 1)
    signs = signs * canonical_multiplier

    return indices, signs.astype(jnp.int32)
