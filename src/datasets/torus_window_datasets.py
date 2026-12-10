"""Cached fixed-window torsion datasets on a flat torus.

The cache stores only empirical target windows. Source samples are generated
from the uniform distribution on T^d, matching the Chen/Lipman torus setup.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

logger = logging.getLogger(__name__)

_TARGET_KEYS = ("target", "val_target", "test_target")


def _cfg_get(cfg_section: Any, field: str, default: Any = None) -> Any:
    if cfg_section is None:
        return default
    return cfg_section.get(field, default)


def _resolve_cache_path(dataset_cfg: Any) -> Path:
    explicit = _cfg_get(dataset_cfg, "cache_path", None)
    if explicit is None:
        explicit = _cfg_get(dataset_cfg, "window_path", None)
    if explicit is not None:
        return Path(str(explicit)).expanduser()

    data_dir = _cfg_get(dataset_cfg, "data_dir", None)
    cache_filename = _cfg_get(dataset_cfg, "cache_filename", None)
    if data_dir is None or cache_filename is None:
        raise ValueError(
            "Cached torus window datasets require either dataset.cache_path "
            "or both dataset.data_dir and dataset.cache_filename."
        )
    return Path(str(data_dir)).expanduser() / str(cache_filename)


def _scalar_int(cache: np.lib.npyio.NpzFile, key: str, fallback: int | None = None) -> int | None:
    if key not in cache:
        return fallback
    value = np.asarray(cache[key])
    if value.shape == ():
        return int(value.item())
    return int(value.reshape(-1)[0])


def _scalar_string(cache: np.lib.npyio.NpzFile, key: str, fallback: str | None = None) -> str | None:
    if key not in cache:
        return fallback
    value = np.asarray(cache[key])
    if value.shape == ():
        return str(value.item())
    return str(value.tolist())


def _string_tuple(cache: np.lib.npyio.NpzFile, key: str, fallback: Any = None) -> tuple[str, ...]:
    if key in cache:
        value = np.asarray(cache[key])
        return tuple(str(item) for item in value.reshape(-1).tolist())
    if fallback is None:
        return ()
    return tuple(str(item) for item in fallback)


def _int_tuple(cache: np.lib.npyio.NpzFile, key: str, fallback: Any = None) -> tuple[int, ...]:
    if key in cache:
        value = np.asarray(cache[key])
        return tuple(int(item) for item in value.reshape(-1).tolist())
    if fallback is None:
        return ()
    return tuple(int(item) for item in fallback)


def _normalize_max_windows(value: int | None) -> int | None:
    if value == -1:
        return None
    return value


def _load_target_array(
    cache: np.lib.npyio.NpzFile,
    key: str,
    *,
    expected_dim: int,
) -> jnp.ndarray:
    if key not in cache:
        raise ValueError(f"Torus window cache is missing required key: {key}")

    array = np.asarray(cache[key], dtype=np.float32)
    if array.ndim != 2:
        raise ValueError(f"{key} must be a 2D array, got shape={array.shape}")
    if array.shape[0] == 0:
        raise ValueError(f"{key} must contain at least one row")
    if array.shape[1] != expected_dim:
        raise ValueError(f"{key} expected dim={expected_dim}, got shape={array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{key} contains NaN or Inf values")
    if np.any(array < 0.0) or np.any(array >= 2.0 * np.pi):
        raise ValueError(f"{key} must contain angles in [0, 2pi)")

    return jnp.asarray(array)


def _sample_uniform_like(target: jnp.ndarray, key: jax.Array) -> jnp.ndarray:
    return jax.random.uniform(
        key,
        shape=target.shape,
        minval=0.0,
        maxval=2.0 * jnp.pi,
        dtype=target.dtype,
    )


def _validate_metadata_match(field: str, cache_value: Any, cfg_value: Any) -> None:
    if cfg_value is None:
        return
    if cache_value is None:
        raise ValueError(
            f"Torus window cache {field}=None does not match "
            f"dataset.{field}={cfg_value!r}"
        )
    if isinstance(cache_value, tuple) or isinstance(cfg_value, (list, tuple)):
        cache_comp = tuple(cache_value)
        cfg_comp = tuple(cfg_value)
    else:
        cache_comp = cache_value
        cfg_comp = cfg_value
    if cache_comp != cfg_comp:
        raise ValueError(
            f"Torus window cache {field}={cache_value!r} does not match "
            f"dataset.{field}={cfg_value!r}"
        )


def _validate_window_metadata(
    *,
    expected_dim: int,
    window_length: int | None,
    angle_indices: tuple[int, ...],
    angle_names: tuple[str, ...],
) -> None:
    if angle_indices and angle_names and len(angle_indices) != len(angle_names):
        raise ValueError(
            "Torus window cache angle_indices and angle_names must have the same "
            f"length, got {len(angle_indices)} vs {len(angle_names)}"
        )
    angle_count = len(angle_indices) if angle_indices else len(angle_names)
    if window_length is None or angle_count == 0:
        return
    metadata_dim = window_length * angle_count
    if metadata_dim != expected_dim:
        raise ValueError(
            f"Torus window metadata implies dim={metadata_dim} "
            f"(window_length={window_length}, angle_count={angle_count}) but "
            f"dataset.dim={expected_dim}"
        )


def _validate_chain_id_count(
    *,
    split_name: str,
    chain_ids: tuple[str, ...],
    chain_count: int | None,
) -> None:
    if chain_count is None or not chain_ids:
        return
    if len(chain_ids) != chain_count:
        raise ValueError(
            f"{split_name}_chain_ids length={len(chain_ids)} does not match "
            f"{split_name}_chain_count={chain_count}"
        )


def load_cached_torus_window_dataset(cfg) -> dict:
    """Load fixed-length torsion windows as an empirical target on T^d."""
    dataset_cfg = cfg.dataset
    cache_path = _resolve_cache_path(dataset_cfg)
    if not cache_path.exists():
        raise FileNotFoundError(
            f"Torus window cache not found: {cache_path}\n"
            "Create it with prepare/sidechainnet.py "
            "before running this dataset."
        )

    expected_dim = int(_cfg_get(dataset_cfg, "dim", 512))
    seed = int(_cfg_get(getattr(cfg, "experiment", None), "seed", 42))

    with np.load(cache_path, allow_pickle=False) as cache:
        targets = {
            key: _load_target_array(cache, key, expected_dim=expected_dim)
            for key in _TARGET_KEYS
        }
        expected_sizes = _cfg_get(dataset_cfg, "expected_split_sizes", {})
        for split, key in (("train", "target"), ("val", "val_target"), ("test", "test_target")):
            expected = expected_sizes.get(split)
            if expected is not None and len(targets[key]) != expected:
                raise ValueError(f"{cache_path}: expected {expected} {split} windows, found {len(targets[key])}.")
        cache_dim = _scalar_int(cache, "dim", None)
        window_length = _scalar_int(
            cache,
            "window_length",
            _cfg_get(dataset_cfg, "window_length", None),
        )
        stride = _scalar_int(cache, "stride", _cfg_get(dataset_cfg, "stride", None))
        max_windows_per_chain = _normalize_max_windows(
            _scalar_int(
                cache,
                "max_windows_per_chain",
                _cfg_get(dataset_cfg, "max_windows_per_chain", None),
            )
        )
        angle_indices = _int_tuple(
            cache,
            "angle_indices",
            _cfg_get(dataset_cfg, "angle_indices", None),
        )
        angle_names = _string_tuple(
            cache,
            "angle_names",
            _cfg_get(dataset_cfg, "angle_names", None),
        )
        source_dataset = _scalar_string(
            cache,
            "source_dataset",
            _cfg_get(dataset_cfg, "source_dataset", "sidechainnet"),
        )
        split_level = _scalar_string(
            cache,
            "split_level",
            _cfg_get(dataset_cfg, "split_level", "chain"),
        )
        train_chain_count = _scalar_int(cache, "train_chain_count", None)
        val_chain_count = _scalar_int(cache, "val_chain_count", None)
        test_chain_count = _scalar_int(cache, "test_chain_count", None)
        train_no_valid_window_chains = _scalar_int(
            cache, "train_no_valid_window_chains", None
        )
        val_no_valid_window_chains = _scalar_int(
            cache, "val_no_valid_window_chains", None
        )
        test_no_valid_window_chains = _scalar_int(
            cache, "test_no_valid_window_chains", None
        )
        train_chain_ids = _string_tuple(cache, "train_chain_ids", ())
        val_chain_ids = _string_tuple(cache, "val_chain_ids", ())
        test_chain_ids = _string_tuple(cache, "test_chain_ids", ())

    if cache_dim is not None and cache_dim != expected_dim:
        raise ValueError(
            f"Torus window cache dim={cache_dim} does not match dataset.dim={expected_dim}"
        )
    _validate_metadata_match(
        "window_length",
        window_length,
        _cfg_get(dataset_cfg, "window_length", None),
    )
    _validate_metadata_match(
        "stride",
        stride,
        _cfg_get(dataset_cfg, "stride", None),
    )
    _validate_metadata_match(
        "max_windows_per_chain",
        max_windows_per_chain,
        _cfg_get(dataset_cfg, "max_windows_per_chain", None),
    )
    _validate_metadata_match(
        "angle_names",
        angle_names,
        _cfg_get(dataset_cfg, "angle_names", None),
    )
    _validate_metadata_match(
        "source_dataset",
        source_dataset,
        _cfg_get(dataset_cfg, "source_dataset", None),
    )
    _validate_metadata_match(
        "split_level",
        split_level,
        _cfg_get(dataset_cfg, "split_level", None),
    )
    _validate_window_metadata(
        expected_dim=expected_dim,
        window_length=window_length,
        angle_indices=angle_indices,
        angle_names=angle_names,
    )
    _validate_chain_id_count(
        split_name="train",
        chain_ids=train_chain_ids,
        chain_count=train_chain_count,
    )
    _validate_chain_id_count(
        split_name="val",
        chain_ids=val_chain_ids,
        chain_count=val_chain_count,
    )
    _validate_chain_id_count(
        split_name="test",
        chain_ids=test_chain_ids,
        chain_count=test_chain_count,
    )

    key = jax.random.PRNGKey(seed)
    key_train, key_val, key_test = jax.random.split(key, 3)
    source = _sample_uniform_like(targets["target"], key_train)
    val_source = _sample_uniform_like(targets["val_target"], key_val)
    test_source = _sample_uniform_like(targets["test_target"], key_test)

    logger.info(
        "Cached torus window dataset '%s' loaded from %s: "
        "train=%d val=%d test=%d dim=%d window_length=%s angles=%s",
        _cfg_get(dataset_cfg, "name", "unknown"),
        cache_path,
        targets["target"].shape[0],
        targets["val_target"].shape[0],
        targets["test_target"].shape[0],
        expected_dim,
        window_length,
        angle_names,
    )

    return {
        "source": source,
        "target": targets["target"],
        "val_source": val_source,
        "val_target": targets["val_target"],
        "test_source": test_source,
        "test_target": targets["test_target"],
        "manifold_type": "torus",
        "dim": expected_dim,
        "source_distribution": "uniform",
        "target_distribution": "empirical_torsion_windows",
        "cache_path": str(cache_path),
        "window_length": window_length,
        "stride": stride,
        "max_windows_per_chain": max_windows_per_chain,
        "angle_indices": angle_indices,
        "angle_names": angle_names,
        "source_dataset": source_dataset,
        "split_level": split_level,
        "train_chain_count": train_chain_count,
        "val_chain_count": val_chain_count,
        "test_chain_count": test_chain_count,
        "train_no_valid_window_chains": train_no_valid_window_chains,
        "val_no_valid_window_chains": val_no_valid_window_chains,
        "test_no_valid_window_chains": test_no_valid_window_chains,
        "train_chain_ids": train_chain_ids,
        "val_chain_ids": val_chain_ids,
        "test_chain_ids": test_chain_ids,
    }
