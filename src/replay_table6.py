#!/usr/bin/env python3
"""Replay saved main-experiment blocks with exhaustive Circular OT.

The confirmatory compute--quality experiment stores each source/target point
block and records the deterministic key used to sample the slice pool.  This
script reconstructs that same pool at the reported ``(N, L)``, replaces only
the deployed coarse-to-fine circle solver by exhaustive cyclic-shift
enumeration, and reports candidate- and final-coupling changes.

The archived method receipt is used as a fail-closed identity check: the
replayed coarse-to-fine final coupling must reproduce its float64 endpoint
cost before the exhaustive comparison is accepted.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("JAX_ENABLE_X64", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
REPO_ROOT = Path(__file__).resolve().parents[1]

from core.circular_ot import (  # noqa: E402
    circular_1d_ot,
    circular_1d_ot_cyclic_chunked,
)
from core.great_circle_projection import sample_plane_directions_gs  # noqa: E402
from strategies.torus_slice import _project_sparse_torus_character
from strategies.replay_shell import sample_replay_characters

PROTOCOL_ID = "min_compute_matched_pareto_gpuwsl_v1"
DEFAULT_RESULTS_ROOT = REPO_ROOT / "replay_inputs" / "table6"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "table6" / "row4"
MANIFOLDS = {"sphere_vmf2vmf": "sphere", "torus_lrwg2lrwg": "torus"}


def make_prng_key(seed: int, *parts: int | str) -> jax.Array:
    import zlib

    key = jax.random.PRNGKey(seed)
    for part in parts:
        if isinstance(part, str):
            part = zlib.crc32(part.encode("utf-8")) & 0xFFFFFFFF
        key = jax.random.fold_in(key, int(part) & 0xFFFFFFFF)
    return key


def file_md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def array_digest(source: np.ndarray, target: np.ndarray) -> str:
    digest = hashlib.sha256()
    for array in (source, target):
        value = np.ascontiguousarray(array)
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(np.asarray(value.shape, dtype=np.int64).tobytes())
        digest.update(value.tobytes())
    return digest.hexdigest()[:20]


def score_permutation_f64(
    manifold: str,
    source: np.ndarray,
    target: np.ndarray,
    permutation: np.ndarray,
) -> float:
    permutation = np.asarray(permutation, dtype=np.int64)
    n = source.shape[0]
    if permutation.shape != (n,) or not np.array_equal(
        np.sort(permutation), np.arange(n)
    ):
        raise ValueError("candidate is not a permutation")
    source64 = np.asarray(source, dtype=np.float64)
    assigned = np.asarray(target, dtype=np.float64)[permutation]
    if manifold == "sphere":
        dots = np.sum(source64 * assigned, axis=1, dtype=np.float64)
        edges = np.arccos(np.clip(dots, -1.0, 1.0)) ** 2
    elif manifold == "torus":
        delta = assigned - source64
        wrapped = np.arctan2(np.sin(delta), np.cos(delta))
        edges = np.sum(wrapped * wrapped, axis=1, dtype=np.float64)
    else:
        raise ValueError(manifold)
    return float(np.mean(edges, dtype=np.float64))


@jax.jit
def sphere_project_angles(source, target, directions):
    def project(direction):
        source_xy = source @ direction
        target_xy = target @ direction
        source_angles = jnp.mod(
            jnp.arctan2(source_xy[:, 1], source_xy[:, 0]), 2.0 * jnp.pi
        )
        target_angles = jnp.mod(
            jnp.arctan2(target_xy[:, 1], target_xy[:, 0]), 2.0 * jnp.pi
        )
        return source_angles, target_angles

    return jax.vmap(project)(directions)


@jax.jit
def torus_project_angles(source, target, indices, coeffs):
    def project(character_indices, character_coeffs):
        return (
            _project_sparse_torus_character(
                source, character_indices, character_coeffs
            ),
            _project_sparse_torus_character(
                target, character_indices, character_coeffs
            ),
        )

    return jax.vmap(project)(indices, coeffs)


@jax.jit
def sphere_ambient_costs(source, target, matchings):
    def cost(matching):
        assigned = target[matching]
        dots = jnp.sum(source * assigned, axis=-1)
        return jnp.mean(jnp.arccos(jnp.clip(dots, -1.0, 1.0)) ** 2)

    return jax.vmap(cost)(matchings)


@jax.jit
def torus_ambient_costs(source, target, matchings):
    def cost(matching):
        assigned = target[matching]
        delta = assigned - source
        wrapped = jnp.arctan2(jnp.sin(delta), jnp.cos(delta))
        return jnp.mean(jnp.sum(wrapped * wrapped, axis=-1))

    return jax.vmap(cost)(matchings)


def make_solver_batches(exact_shift_chunk: int):
    approximate = jax.jit(jax.vmap(circular_1d_ot))
    exhaustive = jax.jit(
        jax.vmap(
            lambda source_angles, target_angles: circular_1d_ot_cyclic_chunked(
                source_angles,
                target_angles,
                chunk_size=exact_shift_chunk,
            )
        )
    )
    return approximate, exhaustive


def load_manifest(results_root: Path) -> list[dict[str, Any]]:
    payload = json.loads(
        (results_root / "exchange" / "manifest.json").read_text(encoding="utf-8")
    )
    if payload.get("protocol_id") != PROTOCOL_ID:
        raise RuntimeError("manifest protocol mismatch")
    return list(payload["cells"])


def load_points(results_root: Path, cell: dict[str, Any]):
    path = results_root / cell["points_path"]
    if file_md5(path) != cell["points_md5"]:
        raise RuntimeError(f"point-file checksum mismatch: {path}")
    with np.load(path) as arrays:
        source = np.ascontiguousarray(arrays["source"], dtype=np.float32)
        target = np.ascontiguousarray(arrays["target"], dtype=np.float32)
    if array_digest(source, target) != cell["batch_digest"]:
        raise RuntimeError(f"point-array digest mismatch: {cell['cell_id']}")
    return source, target


def receipt_cost(results_root: Path, cell_id: str, slice_count: int) -> float:
    payload = json.loads(
        (results_root / "raw" / "methods" / f"{cell_id}.json").read_text(
            encoding="utf-8"
        )
    )
    rows = [
        row
        for row in payload["rows"]
        if row.get("method") == "min" and row.get("slice_count") == slice_count
    ]
    if len(rows) != 1:
        raise RuntimeError(
            f"expected one MIN receipt for {cell_id}, L={slice_count}; got {len(rows)}"
        )
    return float(rows[0]["cost"])


def direction_pool(
    manifold: str,
    source: jax.Array,
    key: jax.Array,
    slice_count: int,
):
    if manifold == "sphere":
        return sample_plane_directions_gs(key, slice_count, source.shape[-1])
    return sample_replay_characters(key, slice_count, source.shape[-1], shell_p=0.5, radius_cap=64)


def replay_block(
    *,
    results_root: Path,
    cell: dict[str, Any],
    slice_count: int,
    direction_chunk: int,
    exact_shift_chunk: int,
    approximate_solver,
    exhaustive_solver,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    manifold = str(cell["manifold"])
    source_np, target_np = load_points(results_root, cell)
    source = jnp.asarray(source_np)
    target = jnp.asarray(target_np)
    key = make_prng_key(
        int(cell["data_seed"]),
        PROTOCOL_ID,
        str(cell["law_id"]),
        int(cell["sample_size"]),
        "min_direction_pool",
    )
    directions = direction_pool(manifold, source, key, slice_count)

    approximate_matchings: list[np.ndarray] = []
    exhaustive_matchings: list[np.ndarray] = []
    approximate_ambient: list[np.ndarray] = []
    exhaustive_ambient: list[np.ndarray] = []
    per_slice_rows: list[dict[str, Any]] = []

    for start in range(0, slice_count, direction_chunk):
        stop = min(start + direction_chunk, slice_count)
        if stop - start != direction_chunk:
            raise ValueError("direction_chunk must divide each audited L")
        if manifold == "sphere":
            source_angles, target_angles = sphere_project_angles(
                source, target, directions[start:stop]
            )
        else:
            indices, coeffs = directions
            source_angles, target_angles = torus_project_angles(
                source,
                target,
                indices[start:stop],
                coeffs[start:stop],
            )

        approximate_circle, approximate_matching = approximate_solver(
            source_angles, target_angles
        )
        exhaustive_circle, exhaustive_matching = exhaustive_solver(
            source_angles, target_angles
        )
        ambient_fn = sphere_ambient_costs if manifold == "sphere" else torus_ambient_costs
        approximate_cost = ambient_fn(source, target, approximate_matching)
        exhaustive_cost = ambient_fn(source, target, exhaustive_matching)
        jax.block_until_ready(
            (
                approximate_circle,
                exhaustive_circle,
                approximate_matching,
                exhaustive_matching,
                approximate_cost,
                exhaustive_cost,
            )
        )

        approx_m = np.asarray(approximate_matching, dtype=np.int32)
        exact_m = np.asarray(exhaustive_matching, dtype=np.int32)
        approx_circle = np.asarray(approximate_circle, dtype=np.float64)
        exact_circle = np.asarray(exhaustive_circle, dtype=np.float64)
        approx_ambient = np.asarray(approximate_cost, dtype=np.float64)
        exact_ambient = np.asarray(exhaustive_cost, dtype=np.float64)
        approximate_matchings.append(approx_m)
        exhaustive_matchings.append(exact_m)
        approximate_ambient.append(approx_ambient)
        exhaustive_ambient.append(exact_ambient)

        for local_index in range(direction_chunk):
            changed = int(np.count_nonzero(approx_m[local_index] != exact_m[local_index]))
            per_slice_rows.append(
                {
                    "cell_id": cell["cell_id"],
                    "law_id": cell["law_id"],
                    "manifold": manifold,
                    "N": int(cell["sample_size"]),
                    "L": slice_count,
                    "slice_index": start + local_index,
                    "assignment_disagreement_count": changed,
                    "assignment_disagreement_fraction": changed / source_np.shape[0],
                    "approximate_circle_cost": float(approx_circle[local_index]),
                    "exhaustive_circle_cost": float(exact_circle[local_index]),
                    "circle_cost_delta": float(
                        exact_circle[local_index] - approx_circle[local_index]
                    ),
                    "approximate_endpoint_cost_f32": float(approx_ambient[local_index]),
                    "exhaustive_endpoint_cost_f32": float(exact_ambient[local_index]),
                }
            )

    approx_match = np.concatenate(approximate_matchings, axis=0)
    exact_match = np.concatenate(exhaustive_matchings, axis=0)
    approx_ambient = np.concatenate(approximate_ambient)
    exact_ambient = np.concatenate(exhaustive_ambient)
    approx_index = int(np.argmin(approx_ambient))
    exact_index = int(np.argmin(exact_ambient))
    approx_final = approx_match[approx_index]
    exact_final = exact_match[exact_index]
    approx_endpoint = score_permutation_f64(
        manifold, source_np, target_np, approx_final
    )
    exact_endpoint = score_permutation_f64(manifold, source_np, target_np, exact_final)
    archived_endpoint = receipt_cost(results_root, str(cell["cell_id"]), slice_count)
    replay_gap = approx_endpoint - archived_endpoint
    receipt_matches = bool(np.isclose(approx_endpoint, archived_endpoint, rtol=1e-12, atol=1e-9))

    final_assignment_changes = int(np.count_nonzero(approx_final != exact_final))
    endpoint_delta = exact_endpoint - approx_endpoint
    block_row = {
        "cell_id": cell["cell_id"],
        "law_id": cell["law_id"],
        "manifold": manifold,
        "N": int(cell["sample_size"]),
        "L": slice_count,
        "data_seed": int(cell["data_seed"]),
        "batch_digest": cell["batch_digest"],
        "archived_endpoint_cost": archived_endpoint,
        "replayed_approximate_endpoint_cost": approx_endpoint,
        "receipt_replay_delta": replay_gap,
        "archived_endpoint_matches": receipt_matches,
        "approximate_selected_slice": approx_index,
        "exhaustive_selected_slice": exact_index,
        "final_coupling_changed": bool(final_assignment_changes),
        "final_assignment_changes": final_assignment_changes,
        "exhaustive_endpoint_cost": exact_endpoint,
        "endpoint_cost_delta": endpoint_delta,
        "endpoint_cost_relative_delta": endpoint_delta / max(abs(approx_endpoint), 1e-300),
        "slices_with_any_disagreement": int(
            np.count_nonzero(np.any(approx_match != exact_match, axis=1))
        ),
        "per_slice_assignment_disagreement_mean": float(
            np.mean(approx_match != exact_match)
        ),
        "per_slice_assignment_disagreement_max": float(
            np.max(np.mean(approx_match != exact_match, axis=1))
        ),
    }
    return block_row, per_slice_rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"no rows for {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compare_with_paper(blocks, slices):
    """Compare discrete solver outcomes in addition to each block's endpoint receipt."""
    directory = REPO_ROOT / "paper_results"
    with (directory / "table6_row4_by_batch.csv").open(newline="") as handle:
        ref_blocks = {r["cell_id"]: r for r in csv.DictReader(handle)}
    with (directory / "table6_row4_by_slice.csv").open(newline="") as handle:
        ref_slices = {(r["cell_id"], int(r["slice_index"])): r for r in csv.DictReader(handle)}
    for row in blocks:
        reference = ref_blocks[row["cell_id"]]
        row["archived_selection_matches"] = all(
            row[key] == int(reference[key]) for key in
            ("approximate_selected_slice", "exhaustive_selected_slice", "final_assignment_changes"))
    for row in slices:
        reference = ref_slices[row["cell_id"], row["slice_index"]]
        row["archived_disagreement_matches"] = row["assignment_disagreement_count"] == int(reference["assignment_disagreement_count"])
        row["archived_cost_delta_matches"] = row["circle_cost_delta"] == float(reference["circle_cost_delta"])
        row["approximate_circle_cost_replay_delta"] = row["approximate_circle_cost"] - float(reference["approximate_circle_cost"])
    return dict(
        endpoint_receipt_mismatches=sum(not r["archived_endpoint_matches"] for r in blocks),
        final_selection_mismatches=sum(not r["archived_selection_matches"] for r in blocks),
        candidate_disagreement_mismatches=sum(not r["archived_disagreement_matches"] for r in slices),
        candidate_cost_delta_mismatches=sum(not r["archived_cost_delta_matches"] for r in slices),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--sample-size", type=int, default=8192)
    parser.add_argument("--batches", type=int, default=6)
    parser.add_argument("--sphere-l", type=int, default=512)
    parser.add_argument("--torus-l", type=int, default=128)
    parser.add_argument(
        "--law-ids",
        default=",".join(MANIFOLDS),
        help="Comma-separated subset of the two core law IDs.",
    )
    parser.add_argument("--direction-chunk", type=int, default=8)
    parser.add_argument("--exact-shift-chunk", type=int, default=128)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    manifest = load_manifest(args.results_root)
    law_ids = [value.strip() for value in args.law_ids.split(",") if value.strip()]
    unknown_laws = sorted(set(law_ids) - set(MANIFOLDS))
    if unknown_laws:
        raise ValueError(f"unknown law IDs: {unknown_laws}")
    requested_l = {
        "sphere_vmf2vmf": args.sphere_l,
        "torus_lrwg2lrwg": args.torus_l,
    }
    cells = [
        cell
        for cell in manifest
        if cell["law_id"] in law_ids
        and int(cell["sample_size"]) == args.sample_size
        and int(cell["batch"]) < args.batches
    ]
    expected_cells = len(law_ids) * args.batches
    if len(cells) != expected_cells:
        raise RuntimeError(f"expected {expected_cells} blocks, found {len(cells)}")
    cells.sort(key=lambda cell: (str(cell["law_id"]), int(cell["batch"])))

    approximate_solver, exhaustive_solver = make_solver_batches(
        args.exact_shift_chunk
    )
    block_rows: list[dict[str, Any]] = []
    per_slice_rows: list[dict[str, Any]] = []
    for index, cell in enumerate(cells, start=1):
        slice_count = int(requested_l[cell["law_id"]])
        print(
            f"[{index}/{len(cells)}] {cell['cell_id']} N={args.sample_size} L={slice_count}",
            flush=True,
        )
        block_row, slice_rows = replay_block(
            results_root=args.results_root,
            cell=cell,
            slice_count=slice_count,
            direction_chunk=args.direction_chunk,
            exact_shift_chunk=args.exact_shift_chunk,
            approximate_solver=approximate_solver,
            exhaustive_solver=exhaustive_solver,
        )
        block_rows.append(block_row)
        per_slice_rows.extend(slice_rows)
        print(
            "  "
            f"slice-disagree={block_row['slices_with_any_disagreement']}/{slice_count}; "
            f"final-changes={block_row['final_assignment_changes']}; "
            f"endpoint-delta={block_row['endpoint_cost_delta']:.3e}",
            flush=True,
        )

    archived_differences = compare_with_paper(block_rows, per_slice_rows)
    total_slices = len(per_slice_rows)
    total_assignments = sum(
        int(row["assignment_disagreement_count"]) for row in per_slice_rows
    )
    total_slice_assignments = sum(int(row["N"]) for row in per_slice_rows)
    changed_slices = sum(
        int(row["assignment_disagreement_count"] > 0) for row in per_slice_rows
    )
    changed_blocks = sum(int(row["final_coupling_changed"]) for row in block_rows)
    final_assignment_changes = sum(
        int(row["final_assignment_changes"]) for row in block_rows
    )
    endpoint_deltas = np.asarray(
        [float(row["endpoint_cost_delta"]) for row in block_rows]
    )
    endpoint_relative_deltas = np.asarray(
        [float(row["endpoint_cost_relative_delta"]) for row in block_rows]
    )
    law_scope = ", ".join(
        f"{MANIFOLDS[law_id]} L={requested_l[law_id]}"
        for law_id in law_ids
    )
    report_line = (
        f"Saved main blocks (N={args.sample_size}; {law_scope}; "
        f"{total_slices:,} slices): per-slice "
        f"disagreement={changed_slices}/{total_slices} slices "
        f"({total_assignments}/{total_slice_assignments} assignments); "
        f"final selected coupling changes={changed_blocks}/{len(block_rows)} blocks "
        f"({final_assignment_changes} assignments); endpoint-cost change "
        f"max|delta|={np.max(np.abs(endpoint_deltas)):.3e}, "
        f"max relative |delta|={np.max(np.abs(endpoint_relative_deltas)):.3e}."
    )
    summary = {
        "protocol_id": PROTOCOL_ID,
        "scope": {
            "sample_size": args.sample_size,
            "law_ids": law_ids,
            "sphere_l": args.sphere_l,
            "torus_l": args.torus_l,
            "blocks": len(block_rows),
            "slices": total_slices,
        },
        "solver": {
            "deployed": "circular_1d_ot coarse-to-fine defaults",
            "reference": "circular_1d_ot_cyclic_chunked exhaustive cyclic shifts",
            "exact_shift_chunk": args.exact_shift_chunk,
            "jax_version": jax.__version__,
            "devices": [str(device) for device in jax.devices()],
        },
        "archived_differences": archived_differences,
        "receipt_identity_check": {
            "passed_blocks": sum(
                int(row["archived_endpoint_matches"])
                for row in block_rows
            ),
            "max_abs_endpoint_cost_delta": max(
                abs(float(row["receipt_replay_delta"])) for row in block_rows
            ),
        },
        "per_slice_disagreement": {
            "slices_with_any_disagreement": changed_slices,
            "total_slices": total_slices,
            "assignment_disagreements": total_assignments,
            "total_slice_assignments": total_slice_assignments,
            "fraction": total_assignments / total_slice_assignments,
        },
        "final_selected_coupling": {
            "changed_blocks": changed_blocks,
            "total_blocks": len(block_rows),
            "assignment_changes": final_assignment_changes,
        },
        "endpoint_cost_change": {
            "mean_delta": float(np.mean(endpoint_deltas)),
            "max_abs_delta": float(np.max(np.abs(endpoint_deltas))),
            "max_abs_relative_delta": float(
                np.max(np.abs(endpoint_relative_deltas))
            ),
        },
        "report_line": report_line,
    }

    write_csv(args.output_dir / "per_slice.csv", per_slice_rows)
    write_csv(args.output_dir / "per_block.csv", block_rows)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(report_line)
    print(f"wrote {args.output_dir}")
    if any(archived_differences.values()):
        raise SystemExit(f"Replay differs from the original records: {archived_differences}. See {args.output_dir}.")


if __name__ == "__main__":
    main()
