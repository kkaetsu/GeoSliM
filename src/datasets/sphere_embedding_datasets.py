"""Cached high-dimensional embedding datasets on the unit sphere.

The expensive part, such as downloading AG News and running BGE, is handled by
materialization scripts. Training only reads a deterministic `.npz` cache.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np

logger = logging.getLogger(__name__)


_REQUIRED_SPLIT_KEYS = (
    "source",
    "target",
    "val_source",
    "val_target",
    "test_source",
    "test_target",
)


def _cfg_get(cfg_section: Any, field: str, default: Any = None) -> Any:
    if cfg_section is None:
        return default
    return cfg_section.get(field, default)


def _resolve_cache_path(dataset_cfg: Any) -> Path:
    explicit = _cfg_get(dataset_cfg, "cache_path", None)
    if explicit is None:
        explicit = _cfg_get(dataset_cfg, "embedding_path", None)
    if explicit is not None:
        return Path(str(explicit)).expanduser()

    data_dir = _cfg_get(dataset_cfg, "data_dir", None)
    cache_filename = _cfg_get(dataset_cfg, "cache_filename", None)
    if data_dir is None or cache_filename is None:
        raise ValueError(
            "Cached sphere embedding datasets require either dataset.cache_path "
            "or both dataset.data_dir and dataset.cache_filename."
        )
    return Path(str(data_dir)).expanduser() / str(cache_filename)


def _scalar_string(cache: np.lib.npyio.NpzFile, key: str, fallback: str | None = None) -> str | None:
    if key not in cache:
        return fallback
    value = np.asarray(cache[key])
    if value.shape == ():
        return str(value.item())
    return str(value.tolist())


def _scalar_int(cache: np.lib.npyio.NpzFile, key: str, fallback: int | None = None) -> int | None:
    if key not in cache:
        return fallback
    value = np.asarray(cache[key])
    if value.shape == ():
        return int(value.item())
    return int(value.reshape(-1)[0])


def _load_unit_array(
    cache: np.lib.npyio.NpzFile,
    key: str,
    *,
    expected_dim: int,
    norm_atol: float,
) -> jnp.ndarray:
    if key not in cache:
        raise ValueError(f"Embedding cache is missing required key: {key}")

    array = np.asarray(cache[key], dtype=np.float32)
    if array.ndim != 2:
        raise ValueError(f"{key} must be a 2D array, got shape={array.shape}")
    if array.shape[0] == 0:
        raise ValueError(f"{key} must contain at least one row")
    if array.shape[1] != expected_dim:
        raise ValueError(
            f"{key} expected dim={expected_dim}, got shape={array.shape}"
        )
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{key} contains NaN or Inf values")

    norms = np.linalg.norm(array, axis=1)
    if np.any(norms <= 0):
        raise ValueError(f"{key} contains zero vectors")
    if not np.allclose(norms, 1.0, atol=norm_atol, rtol=0.0):
        max_error = float(np.max(np.abs(norms - 1.0)))
        raise ValueError(
            f"{key} is not on the unit sphere: max |norm-1|={max_error:.6g}"
        )

    return jnp.asarray(array)


def _validate_pair_lengths(data: dict[str, jnp.ndarray], left_key: str, right_key: str) -> None:
    if data[left_key].shape[0] != data[right_key].shape[0]:
        raise ValueError(
            f"{left_key} and {right_key} must have the same number of rows, "
            f"got {data[left_key].shape[0]} vs {data[right_key].shape[0]}"
        )


def _validate_metadata_match(field: str, cache_value: Any, cfg_value: Any) -> None:
    if cache_value is None or cfg_value is None:
        return
    if str(cache_value) != str(cfg_value):
        raise ValueError(
            f"Embedding cache {field}={cache_value!r} does not match "
            f"dataset.{field}={cfg_value!r}"
        )


def load_cached_sphere_embedding_dataset(cfg) -> dict:
    """Load a precomputed embedding dataset as points on S^{d-1}.

    Expected `.npz` keys:
      source, target, val_source, val_target, test_source, test_target

    Optional scalar metadata keys:
      source_label, target_label, source_label_id, target_label_id,
      embedding_model, original_dataset
    """
    dataset_cfg = cfg.dataset
    cache_path = _resolve_cache_path(dataset_cfg)
    if not cache_path.exists():
        raise FileNotFoundError(
            f"Embedding cache not found: {cache_path}\n"
            "Create it with prepare/materialize_ag_news_bge_sphere.py before "
            "running this dataset."
        )

    expected_dim = int(_cfg_get(dataset_cfg, "dim", 1024))
    norm_atol = float(_cfg_get(dataset_cfg, "norm_atol", 1e-5))

    with np.load(cache_path, allow_pickle=False) as cache:
        data = {
            key: _load_unit_array(
                cache,
                key,
                expected_dim=expected_dim,
                norm_atol=norm_atol,
            )
            for key in _REQUIRED_SPLIT_KEYS
        }

        source_label = _scalar_string(
            cache, "source_label", _cfg_get(dataset_cfg, "source_label", None)
        )
        target_label = _scalar_string(
            cache, "target_label", _cfg_get(dataset_cfg, "target_label", None)
        )
        source_label_id = _scalar_int(
            cache, "source_label_id", _cfg_get(dataset_cfg, "source_label_id", None)
        )
        target_label_id = _scalar_int(
            cache, "target_label_id", _cfg_get(dataset_cfg, "target_label_id", None)
        )
        embedding_model = _scalar_string(
            cache, "embedding_model", _cfg_get(dataset_cfg, "embedding_model", None)
        )
        original_dataset = _scalar_string(
            cache, "original_dataset", _cfg_get(dataset_cfg, "original_dataset", None)
        )

    expected_sizes = _cfg_get(dataset_cfg, "expected_split_sizes", {})
    for split, prefix in (("train", ""), ("val", "val_"), ("test", "test_")):
        _validate_pair_lengths(data, prefix + "source", prefix + "target")
        actual = len(data[prefix + "source"])
        expected = expected_sizes.get(split)
        if expected is not None and actual != expected:
            raise ValueError(
                f"{cache_path}: expected {expected} {split} embeddings per class, found {actual}."
            )
    _validate_metadata_match(
        "source_label",
        source_label,
        _cfg_get(dataset_cfg, "source_label", None),
    )
    _validate_metadata_match(
        "target_label",
        target_label,
        _cfg_get(dataset_cfg, "target_label", None),
    )
    _validate_metadata_match(
        "source_label_id",
        source_label_id,
        _cfg_get(dataset_cfg, "source_label_id", None),
    )
    _validate_metadata_match(
        "target_label_id",
        target_label_id,
        _cfg_get(dataset_cfg, "target_label_id", None),
    )
    _validate_metadata_match(
        "embedding_model",
        embedding_model,
        _cfg_get(dataset_cfg, "embedding_model", None),
    )
    _validate_metadata_match(
        "original_dataset",
        original_dataset,
        _cfg_get(dataset_cfg, "original_dataset", None),
    )

    logger.info(
        "Cached sphere embedding dataset '%s' loaded from %s: "
        "train=%d val=%d test=%d dim=%d source=%s target=%s",
        _cfg_get(dataset_cfg, "name", "unknown"),
        cache_path,
        data["source"].shape[0],
        data["val_source"].shape[0],
        data["test_source"].shape[0],
        expected_dim,
        source_label,
        target_label,
    )

    return {
        **data,
        "manifold_type": "sphere",
        "dim": expected_dim,
        "source_distribution": "empirical",
        "cache_path": str(cache_path),
        "source_label": source_label,
        "target_label": target_label,
        "source_label_id": source_label_id,
        "target_label_id": target_label_id,
        "embedding_model": embedding_model,
        "original_dataset": original_dataset,
    }
