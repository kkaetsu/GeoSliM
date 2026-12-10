"""The coupling rules used in the manuscript."""
import jax
import jax.numpy as jnp
from strategies.geodesic_slice_sd import compute_geodesic_slice_sd_min_matching
from strategies.ot_geodesic_sphere_sd import compute_ot_geodesic_sphere_sd_matching
from strategies.ot_geodesic_torus import compute_ot_geodesic_torus_matching

def random_walk_matching(geom_dict, source, target, spectral_weights, n_eigenfunctions,
                         secondary_iters, weight_type, iter_budget, eps, tau_temperature, key):
    from rw_matching import key_seed, timed_walk
    return timed_walk(source, target, key_seed(key), iter_budget)


def _identity_matching(
    geom_dict,
    source: jnp.ndarray,
    target: jnp.ndarray,
    spectral_weights: jnp.ndarray,
    n_eigenfunctions: int,
    secondary_iters: int,
    weight_type: str,
    iter_budget: int,
    eps: float,
    tau_temperature: float,
    key: jax.Array,
) -> jnp.ndarray:
    """Identity matching baseline (random coupling).

    Returns source indices unchanged, used for comparison with other strategies.
    All parameters except source are ignored (unified signature requirement).
    """
    # 未使用引数を明示（統一シグネチャのため受け取るが使用しない）
    del geom_dict, target, spectral_weights, n_eigenfunctions
    del secondary_iters, weight_type, iter_budget, eps, tau_temperature, key
    return jnp.arange(source.shape[0])

def get_matching_fn(name):
    return {
        "rfm": _identity_matching,
        "geodesic_slice_sd_min": compute_geodesic_slice_sd_min_matching,
        "torus_character_slice_min": random_walk_matching,
        "ot_geodesic_sphere_sd": compute_ot_geodesic_sphere_sd_matching,
        "ot_geodesic_torus": compute_ot_geodesic_torus_matching,
    }[name]
