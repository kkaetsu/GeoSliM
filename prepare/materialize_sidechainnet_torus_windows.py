"""Window extraction from observed SidechainNet backbone angles."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class ProteinAngles:
    chain_id: str
    angles: np.ndarray
    valid_residues: np.ndarray


def _maybe_degrees_to_radians(values: np.ndarray, input_unit: str) -> np.ndarray:
    if input_unit == "radians":
        return values
    if input_unit == "degrees":
        return values * np.pi / 180.0

    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return values
    if float(np.nanmax(np.abs(finite))) > 2.0 * np.pi + 1e-3:
        return values * np.pi / 180.0
    return values


def _valid_window_starts(
    selected_angles: np.ndarray,
    valid_residues: np.ndarray,
    *,
    window_length: int,
    stride: int,
) -> list[int]:
    n_residues = selected_angles.shape[0]
    if n_residues < window_length:
        return []

    finite_rows = np.all(np.isfinite(selected_angles), axis=1)
    valid_rows = finite_rows & valid_residues
    starts: list[int] = []
    for start in range(0, n_residues - window_length + 1, stride):
        stop = start + window_length
        if bool(np.all(valid_rows[start:stop])):
            starts.append(start)
    return starts


def _windows_for_chain(
    chain: ProteinAngles,
    *,
    angle_indices: tuple[int, ...],
    window_length: int,
    stride: int,
    max_windows_per_chain: int | None,
    rng: np.random.Generator,
    input_unit: str,
) -> np.ndarray:
    if max(angle_indices) >= chain.angles.shape[1]:
        raise ValueError(
            f"Requested angle index {max(angle_indices)} but chain {chain.chain_id} "
            f"has only {chain.angles.shape[1]} angle columns"
        )

    selected = chain.angles[:, angle_indices]
    selected = _maybe_degrees_to_radians(selected, input_unit)
    starts = _valid_window_starts(
        selected,
        chain.valid_residues,
        window_length=window_length,
        stride=stride,
    )
    if not starts:
        return np.empty((0, window_length * len(angle_indices)), dtype=np.float32)

    if max_windows_per_chain is not None and len(starts) > max_windows_per_chain:
        starts = sorted(
            rng.choice(starts, size=max_windows_per_chain, replace=False).tolist()
        )

    windows = [
        np.mod(selected[start:start + window_length].reshape(-1), 2.0 * np.pi)
        for start in starts
    ]
    return np.asarray(windows, dtype=np.float32)


def _materialize_split(
    chains: list[ProteinAngles],
    *,
    angle_indices: tuple[int, ...],
    window_length: int,
    stride: int,
    max_windows_per_chain: int | None,
    seed: int,
    input_unit: str,
) -> tuple[np.ndarray, int]:
    windows: list[np.ndarray] = []
    no_valid_window = 0
    for chain_idx, chain in enumerate(chains):
        rng = np.random.default_rng(seed + chain_idx)
        chain_windows = _windows_for_chain(
            chain,
            angle_indices=angle_indices,
            window_length=window_length,
            stride=stride,
            max_windows_per_chain=max_windows_per_chain,
            rng=rng,
            input_unit=input_unit,
        )
        if chain_windows.shape[0] == 0:
            no_valid_window += 1
            continue
        windows.append(chain_windows)

    dim = window_length * len(angle_indices)
    if not windows:
        return np.empty((0, dim), dtype=np.float32), no_valid_window
    return np.vstack(windows).astype(np.float32), no_valid_window
