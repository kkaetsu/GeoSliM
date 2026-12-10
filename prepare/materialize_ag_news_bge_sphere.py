#!/usr/bin/env python3
"""Materialize AG News BGE embeddings as cached sphere datasets.

Outputs are consumed by `datasets.sphere_embedding_datasets`.
The default run creates:
  - Business -> Sports
"""

from __future__ import annotations

import argparse
import re
from importlib.metadata import version
from pathlib import Path
from typing import Iterable

import numpy as np


DATASET = "fancyzhx/ag_news"
MODEL = "BAAI/bge-large-en-v1.5"
DATASET_REVISION = "eb185aade064a813bc0b7f42de02595523103ca4"
MODEL_REVISION = "d4aa6901d3a41ba39fb536a557fa166f842b0e09"

LABELS = {
    "world": 0,
    "sports": 1,
    "business": 2,
    "sci_tech": 3,
}

LABEL_NAMES = {
    0: "World",
    1: "Sports",
    2: "Business",
    3: "Sci/Tech",
}

PAIRS = {
    "business_to_sports": ("business", "sports"),
}


def _import_hf_datasets():
    from importlib import import_module
    return import_module("datasets")


def _load_sentence_transformer(model_name: str, device: str | None, revision: str | None):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise SystemExit(
            "Missing optional dependency `sentence-transformers`. Install with:\n"
            "  python -m pip install -r requirements-agnews.txt"
        ) from exc

    kwargs = {"revision": revision}
    if device:
        kwargs["device"] = device
    return SentenceTransformer(model_name, **kwargs)


def _model_slug(model_name: str) -> str:
    basename = model_name.split("/")[-1]
    return re.sub(r"[^a-z0-9]+", "_", basename.lower()).strip("_")


def _parse_pairs(values: Iterable[str]) -> list[str]:
    pair_names: list[str] = []
    for value in values:
        if value == "all":
            pair_names.extend(PAIRS)
        else:
            pair_names.append(value)
    deduped: list[str] = []
    for name in pair_names:
        if name not in PAIRS:
            raise ValueError(f"Unknown pair {name!r}. Available: {sorted(PAIRS)}")
        if name not in deduped:
            deduped.append(name)
    return deduped


def _texts_for_label(dataset_split, label_id: int) -> list[str]:
    return [
        str(row["text"])
        for row in dataset_split
        if int(row["label"]) == label_id
    ]


def _validate_positive_optional_count(name: str, value: int | None) -> None:
    if value is not None and value <= 0:
        raise ValueError(f"{name} must be positive when provided")


def _validate_positive_int(name: str, value: int) -> None:
    if value <= 0:
        raise ValueError(f"{name} must be positive")


def _require_non_empty_texts(
    texts: list[str],
    *,
    split_name: str,
    label_id: int,
    dataset_name: str,
) -> None:
    if texts:
        return
    label_name = LABEL_NAMES.get(label_id, str(label_id))
    raise ValueError(
        f"{label_name} {split_name} split is empty for dataset {dataset_name!r}. "
        "Check the dataset id, label mapping, and count limits."
    )


def _split_train_val(
    texts: list[str],
    *,
    val_ratio: float,
    seed: int,
    max_train_per_class: int | None,
) -> tuple[list[str], list[str]]:
    if not 0.0 < val_ratio < 1.0:
        raise ValueError("validation_ratio must be in the open interval (0, 1)")
    _validate_positive_optional_count("max_train_per_class", max_train_per_class)
    if not texts:
        raise ValueError("Cannot split an empty text list")
    if len(texts) < 2:
        raise ValueError("Need at least two texts to create train and validation splits")

    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(texts))
    n_val = int(round(len(texts) * val_ratio))
    n_val = min(max(n_val, 1), len(texts) - 1)
    val_idx = indices[:n_val]
    train_idx = indices[n_val:]
    if max_train_per_class is not None:
        train_idx = train_idx[:max_train_per_class]
    return [texts[i] for i in train_idx], [texts[i] for i in val_idx]


def _limit_texts(texts: list[str], max_count: int | None) -> list[str]:
    if max_count is None:
        return texts
    return texts[:max_count]


def _normalize_rows(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if np.any(norms <= 0):
        raise ValueError("Embedding model produced a zero vector")
    return values / norms


def _encode_texts(
    model,
    texts: list[str],
    *,
    batch_size: int,
    show_progress_bar: bool,
) -> np.ndarray:
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=show_progress_bar,
    )
    return _normalize_rows(embeddings)


def _truncate_pair(left: np.ndarray, right: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = min(left.shape[0], right.shape[0])
    return left[:n], right[:n]


def _write_pair_cache(
    output_path: Path,
    *,
    source: np.ndarray,
    target: np.ndarray,
    val_source: np.ndarray,
    val_target: np.ndarray,
    test_source: np.ndarray,
    test_target: np.ndarray,
    source_label_id: int,
    target_label_id: int,
    embedding_model: str,
    original_dataset: str,
    provenance: dict,
) -> None:
    source_count_before_pairing = source.shape[0]
    target_count_before_pairing = target.shape[0]
    val_source_count_before_pairing = val_source.shape[0]
    val_target_count_before_pairing = val_target.shape[0]
    test_source_count_before_pairing = test_source.shape[0]
    test_target_count_before_pairing = test_target.shape[0]

    source, target = _truncate_pair(source, target)
    val_source, val_target = _truncate_pair(val_source, val_target)
    test_source, test_target = _truncate_pair(test_source, test_target)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        source=source.astype(np.float32),
        target=target.astype(np.float32),
        val_source=val_source.astype(np.float32),
        val_target=val_target.astype(np.float32),
        test_source=test_source.astype(np.float32),
        test_target=test_target.astype(np.float32),
        source_label=LABEL_NAMES[source_label_id],
        target_label=LABEL_NAMES[target_label_id],
        source_label_id=np.array(source_label_id, dtype=np.int64),
        target_label_id=np.array(target_label_id, dtype=np.int64),
        embedding_model=embedding_model,
        original_dataset=original_dataset,
        **provenance,
        source_count_before_pairing=np.array(source_count_before_pairing, dtype=np.int64),
        target_count_before_pairing=np.array(target_count_before_pairing, dtype=np.int64),
        val_source_count_before_pairing=np.array(val_source_count_before_pairing, dtype=np.int64),
        val_target_count_before_pairing=np.array(val_target_count_before_pairing, dtype=np.int64),
        test_source_count_before_pairing=np.array(test_source_count_before_pairing, dtype=np.int64),
        test_target_count_before_pairing=np.array(test_target_count_before_pairing, dtype=np.int64),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pair",
        action="append",
        choices=["all", *PAIRS.keys()],
        default=None,
        help="Pair to materialize. Repeat to write multiple pairs.",
    )
    parser.add_argument(
        "--dataset-name",
        default=DATASET,
        help="Hugging Face dataset id with AG News-compatible text/label fields.",
    )
    parser.add_argument(
        "--model-name",
        default=MODEL,
        help="SentenceTransformer-compatible embedding model.",
    )
    parser.add_argument(
        "--output-dir",
        default="data/ag_news_bge",
        help="Directory for `.npz` cache files.",
    )
    parser.add_argument("--dataset-revision", help="Override the default AG News snapshot")
    parser.add_argument("--model-revision", help="Override the default BGE snapshot")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-ratio", type=float, default=0.1)
    parser.add_argument("--max-train-per-class", type=int, default=None)
    parser.add_argument("--max-val-per-class", type=int, default=None,
                        help="Keep the first validation examples after constructing the full split")
    parser.add_argument("--max-test-per-class", type=int, default=None)
    parser.add_argument("--device", default=None, help="Optional torch device, e.g. cuda or cpu.")
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable SentenceTransformer progress bars.",
    )
    args = parser.parse_args()
    if args.pair is None:
        args.pair = ["all"]
    return args


def main() -> None:
    args = parse_args()
    _validate_positive_int("batch_size", args.batch_size)
    _validate_positive_optional_count("max_train_per_class", args.max_train_per_class)
    _validate_positive_optional_count("max_val_per_class", args.max_val_per_class)
    _validate_positive_optional_count("max_test_per_class", args.max_test_per_class)

    pair_names = _parse_pairs(args.pair)
    output_dir = Path(args.output_dir)
    model_slug = _model_slug(args.model_name)

    needed_label_slugs = {
        label_slug
        for pair_name in pair_names
        for label_slug in PAIRS[pair_name]
    }
    needed_label_ids = {LABELS[label_slug] for label_slug in needed_label_slugs}

    hf_datasets = _import_hf_datasets()
    dataset_revision = args.dataset_revision or (DATASET_REVISION if args.dataset_name == DATASET else None)
    model_revision = args.model_revision or (MODEL_REVISION if args.model_name == MODEL else None)
    dataset = hf_datasets.load_dataset(args.dataset_name, revision=dataset_revision)
    train_split = dataset["train"]
    test_split = dataset["test"]

    split_texts: dict[tuple[str, int], list[str]] = {}
    for label_id in sorted(needed_label_ids):
        train_texts_raw = _texts_for_label(train_split, label_id)
        _require_non_empty_texts(
            train_texts_raw,
            split_name="raw train",
            label_id=label_id,
            dataset_name=args.dataset_name,
        )
        train_texts, val_texts = _split_train_val(
            train_texts_raw,
            val_ratio=args.validation_ratio,
            seed=args.seed + label_id,
            max_train_per_class=args.max_train_per_class,
        )
        val_texts = _limit_texts(val_texts, args.max_val_per_class)
        test_texts = _limit_texts(
            _texts_for_label(test_split, label_id),
            args.max_test_per_class,
        )
        _require_non_empty_texts(
            train_texts,
            split_name="train",
            label_id=label_id,
            dataset_name=args.dataset_name,
        )
        _require_non_empty_texts(
            val_texts,
            split_name="validation",
            label_id=label_id,
            dataset_name=args.dataset_name,
        )
        _require_non_empty_texts(
            test_texts,
            split_name="test",
            label_id=label_id,
            dataset_name=args.dataset_name,
        )
        split_texts[("train", label_id)] = train_texts
        split_texts[("val", label_id)] = val_texts
        split_texts[("test", label_id)] = test_texts
        print(
            f"{LABEL_NAMES[label_id]}: train={len(train_texts)} "
            f"val={len(val_texts)} test={len(test_texts)}"
        )

    model = _load_sentence_transformer(args.model_name, args.device, model_revision)

    embeddings: dict[tuple[str, int], np.ndarray] = {}
    for key, texts in split_texts.items():
        split_name, label_id = key
        print(f"Embedding {split_name}/{LABEL_NAMES[label_id]} ({len(texts)} texts)")
        embeddings[key] = _encode_texts(
            model,
            texts,
            batch_size=args.batch_size,
            show_progress_bar=not args.no_progress,
        )

    for pair_name in pair_names:
        source_slug, target_slug = PAIRS[pair_name]
        source_id = LABELS[source_slug]
        target_id = LABELS[target_slug]
        output_path = output_dir / f"ag_news_{model_slug}_{pair_name}.npz"
        _write_pair_cache(
            output_path,
            source=embeddings[("train", source_id)],
            target=embeddings[("train", target_id)],
            val_source=embeddings[("val", source_id)],
            val_target=embeddings[("val", target_id)],
            test_source=embeddings[("test", source_id)],
            test_target=embeddings[("test", target_id)],
            source_label_id=source_id,
            target_label_id=target_id,
            embedding_model=args.model_name,
            original_dataset=args.dataset_name,
            provenance=dict(dataset_revision=dataset_revision or "unspecified",
                            model_revision=model_revision or "unspecified", split_seed=args.seed,
                            validation_ratio=args.validation_ratio,
                            **{v.replace("-", "_") + "_version": version(v)
                               for v in ("datasets", "pyarrow", "sentence-transformers", "transformers", "torch")}),
        )
        print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
