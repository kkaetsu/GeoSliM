"""Synthetic flat-torus data, including the independent LRWG mixtures."""
import jax
import jax.numpy as jnp
import numpy as np
import logging
logger = logging.getLogger(__name__)


def _sample_torus_uniform(n_samples: int, dim: int, key: jax.Array) -> jnp.ndarray:
    """T^d上の一様サンプリング: [0, 2pi)^d"""
    return jax.random.uniform(key, shape=(n_samples, dim), minval=0.0, maxval=2.0 * jnp.pi)


def sample_wrapped_gaussian_pair(
    *,
    dim: int,
    n_samples: int,
    scale: float,
    n_mixtures: int,
    key: jax.Array,
    centers: jax.Array | np.ndarray | None = None,
) -> dict[str, jnp.ndarray]:
    """Wrapped Gaussian target と uniform source の pair をサンプルする。"""
    if centers is None:
        k_center, k_component, k_tangent, k_source = jax.random.split(key, 4)
        centers = jax.random.uniform(k_center, (n_mixtures, dim)) * 2 * jnp.pi
    else:
        k_component, k_tangent, k_source = jax.random.split(key, 3)
        centers = jnp.asarray(centers)
        if centers.ndim != 2 or centers.shape[1] != dim:
            raise ValueError(
                f"wrapped Gaussian centers must have shape (n_mixtures, {dim}), "
                f"got {tuple(centers.shape)}"
            )
        n_mixtures = int(centers.shape[0])
    component_idx = jax.random.randint(k_component, (n_samples,), 0, n_mixtures)
    means = centers[component_idx]
    tangent_vecs = jax.random.normal(k_tangent, (n_samples, dim)) * scale
    target = (means + tangent_vecs) % (2 * jnp.pi)
    source = _sample_torus_uniform(n_samples, dim, k_source)

    return {
        "source": jnp.array(source),
        "target": jnp.array(target),
        "centers": jnp.array(centers),
    }


def _split_synthetic_torus_dataset(
    *,
    source_all: np.ndarray,
    target_all: np.ndarray,
    dim: int,
    metadata: dict | None = None,
) -> dict:
    """合成 torus dataset を 80/10/10 に分割する."""
    n_samples = source_all.shape[0]
    n_train = int(n_samples * 0.8)
    n_val = int(n_samples * 0.1)

    result = {
        "source": jnp.array(source_all[:n_train]),
        "target": jnp.array(target_all[:n_train]),
        "val_source": jnp.array(source_all[n_train:n_train + n_val]),
        "val_target": jnp.array(target_all[n_train:n_train + n_val]),
        "test_source": jnp.array(source_all[n_train + n_val:]),
        "test_target": jnp.array(target_all[n_train + n_val:]),
        "manifold_type": "torus",
        "dim": dim,
    }
    if metadata:
        for key, value in metadata.items():
            if isinstance(value, np.ndarray):
                result[key] = jnp.array(value)
            else:
                result[key] = value
    return result


def _make_low_rank_factor_loadings(
    rng: np.random.Generator,
    *,
    n_mixtures: int,
    dim: int,
    rank: int,
    factor_scale: float,
) -> np.ndarray:
    """低ランク相関用の直交 factor loading を生成する."""
    effective_rank = min(rank, dim)
    loadings = np.empty((n_mixtures, dim, effective_rank), dtype=np.float32)

    for component in range(n_mixtures):
        raw = rng.normal(size=(dim, effective_rank))
        q, _ = np.linalg.qr(raw, mode="reduced")
        loadings[component] = (q[:, :effective_rank] * factor_scale).astype(np.float32)

    return loadings


def _sample_low_rank_wrapped_gaussian_mixture_np(
    rng: np.random.Generator,
    *,
    n_samples: int,
    dim: int,
    n_mixtures: int,
    rank: int,
    factor_scale: float,
    noise_scale: float,
    centers: np.ndarray | None = None,
    factor_loadings: np.ndarray | None = None,
    chunk_size: int = 4096,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """低ランク相関 wrapped Gaussian mixture を chunked にサンプルする."""
    effective_rank = min(rank, dim)
    if centers is None:
        centers = rng.uniform(0.0, 2.0 * np.pi, size=(n_mixtures, dim)).astype(np.float32)
    else:
        centers = np.asarray(centers, dtype=np.float32)
    if factor_loadings is None:
        factor_loadings = _make_low_rank_factor_loadings(
            rng,
            n_mixtures=n_mixtures,
            dim=dim,
            rank=effective_rank,
            factor_scale=factor_scale,
        )
    else:
        factor_loadings = np.asarray(factor_loadings, dtype=np.float32)

    assignments = rng.integers(0, n_mixtures, size=n_samples)
    samples = np.empty((n_samples, dim), dtype=np.float32)

    for component in range(n_mixtures):
        idx = np.flatnonzero(assignments == component)
        if idx.size == 0:
            continue
        center = centers[component]
        loading = factor_loadings[component]
        for start in range(0, idx.size, chunk_size):
            chunk_idx = idx[start:start + chunk_size]
            latent = rng.normal(size=(chunk_idx.size, effective_rank)).astype(np.float32)
            noise = rng.normal(size=(chunk_idx.size, dim)).astype(np.float32)
            correlated = latent @ loading.T
            chunk = center[None, :] + correlated + float(noise_scale) * noise
            samples[chunk_idx] = np.mod(chunk, 2.0 * np.pi).astype(np.float32)

    return samples, centers, factor_loadings


def load_low_rank_wrapped_gaussian_mixture_dataset(cfg) -> dict:
    """低ランク相関 wrapped Gaussian mixture -> mixture dataset を生成する."""
    dataset_cfg = cfg.dataset
    dim = int(dataset_cfg.dim)
    n_samples = int(dataset_cfg.n_samples)
    n_mixtures = int(dataset_cfg.get("n_mixtures", 4))
    rank = int(dataset_cfg.get("rank", min(4, dim)))
    factor_scale = float(dataset_cfg.get("factor_scale", 0.45))
    noise_scale = float(dataset_cfg.get("noise_scale", 0.08))
    source_distribution = dataset_cfg.get("source_distribution", "low_rank_wrapped_gaussian_mixture")
    source_n_mixtures = int(dataset_cfg.get("source_n_mixtures", n_mixtures))
    source_rank = int(dataset_cfg.get("source_rank", rank))
    source_factor_scale = float(dataset_cfg.get("source_factor_scale", factor_scale))
    source_noise_scale = float(dataset_cfg.get("source_noise_scale", noise_scale))
    seed = int(cfg.experiment.get("seed", 42))

    rng = np.random.default_rng(seed)
    source_all, source_centers, source_factor_loadings = _sample_low_rank_wrapped_gaussian_mixture_np(
        rng,
        n_samples=n_samples,
        dim=dim,
        n_mixtures=source_n_mixtures,
        rank=source_rank,
        factor_scale=source_factor_scale,
        noise_scale=source_noise_scale,
    )
    target_all, target_centers, target_factor_loadings = _sample_low_rank_wrapped_gaussian_mixture_np(
        rng,
        n_samples=n_samples,
        dim=dim,
        n_mixtures=n_mixtures,
        rank=rank,
        factor_scale=factor_scale,
        noise_scale=noise_scale,
    )

    logger.info(
        "T^%d low-rank wrapped Gaussian dataset: n_samples=%d, source_mixtures=%d, "
        "target_mixtures=%d, source_rank=%d, target_rank=%d",
        dim,
        n_samples,
        source_n_mixtures,
        n_mixtures,
        min(source_rank, dim),
        min(rank, dim),
    )

    return _split_synthetic_torus_dataset(
        source_all=source_all,
        target_all=target_all,
        dim=dim,
        metadata={
            "source_distribution": source_distribution,
            "source_n_mixtures": source_n_mixtures,
            "source_rank": min(source_rank, dim),
            "source_factor_scale": source_factor_scale,
            "source_noise_scale": source_noise_scale,
            "source_centers": source_centers,
            "source_factor_loadings": source_factor_loadings,
            "target_distribution": "low_rank_wrapped_gaussian_mixture",
            "target_n_mixtures": n_mixtures,
            "target_rank": min(rank, dim),
            "target_factor_scale": factor_scale,
            "target_noise_scale": noise_scale,
            "target_centers": target_centers,
            "target_factor_loadings": target_factor_loadings,
        },
    )
