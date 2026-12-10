"""Tagged independent NumPy streams and chunked LRWG sampling for the timing batches."""
import numpy as np


def _source_target_rngs(seed: int) -> tuple[np.random.Generator, np.random.Generator]:
    """Return tagged independent streams so source changes cannot redraw target."""
    source_rng = np.random.default_rng(np.random.SeedSequence([seed, 0x535243]))
    target_rng = np.random.default_rng(np.random.SeedSequence([seed, 0x544754]))
    return source_rng, target_rng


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
