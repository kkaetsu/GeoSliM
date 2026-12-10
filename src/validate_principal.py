"""Compare both circle solvers and their selected couplings (Table 6, row 3)."""
import argparse
import csv
from functools import partial
from pathlib import Path

from validate_projected import make_sphere_slice_angles, make_torus_slice_angles, _coarse_vmap
from core.circular_ot import circular_1d_ot_cyclic_chunked

import jax
import jax.numpy as jnp
import numpy as np


@partial(jax.jit, static_argnames=("manifold",))
def endpoint_cost(source, target, permutation, manifold):
    paired = target[permutation]
    if manifold == "sphere":
        distances = jnp.arccos(jnp.clip((source * paired).sum(axis=1), -1., 1.))
        return jnp.mean(distances ** 2)
    delta = paired - source
    return jnp.mean(jnp.sum(jnp.arctan2(jnp.sin(delta), jnp.cos(delta)) ** 2, axis=1))


def realized_costs(a, b, permutations):
    diff = abs(a - np.take_along_axis(b, permutations, axis=1))
    return np.mean(np.minimum(diff, 2 * np.pi - diff) ** 2, axis=1)


def check_batch(manifold, n, slices, seed):
    generator = make_sphere_slice_angles if manifold == "sphere" else make_torus_slice_angles
    (a, b), (x, y) = generator(seed, n, slices, include_endpoints=True)
    source, target = jnp.asarray(x), jnp.asarray(y)

    def candidates(fn):
        values = []
        perms = []
        for angles_x, angles_y in zip(a, b):
            value, perm = fn(angles_x[None, :], angles_y[None, :])
            values.append(float(value[0]))
            perms.append(np.asarray(perm[0]))
        scores = [float(endpoint_cost(source, target, perm, manifold)) for perm in perms]
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite endpoint cost")
        return np.asarray(values), np.stack(perms), int(np.argmin(scores))

    coarse, p, i = candidates(_coarse_vmap)
    exact, q, j = candidates(exhaustive)
    errors = abs(realized_costs(a, b, p) - realized_costs(a, b, q))
    return dict(manifold=manifold, N=n, seed=seed, directions=slices,
                slices_with_any_disagreement=int((p != q).any(axis=1).sum()),
                max_assignment_disagreement=float((p != q).mean(axis=1).max()),
                max_returned_cost_difference=float(abs(coarse - exact).max()),
                max_realized_cost_difference=float(errors.max()), approximate_selected_slice=i,
                exhaustive_selected_slice=j, final_assignment_changes=int(np.count_nonzero(p[i] != q[j])))


exhaustive = jax.jit(jax.vmap(lambda a, b: circular_1d_ot_cyclic_chunked(a, b, chunk_size=128)))


def integers(text):
    return [int(v) for v in text.split(",")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=integers, default=[1024, 8192])
    parser.add_argument("--seeds", type=integers, default=[0, 1, 2])
    parser.add_argument("--slices", type=int, default=32)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if min(args.sizes) < 1 or args.slices < 1:
        parser.error("Sizes and slices must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    with (args.output_dir / "projected_by_batch.csv").open("x", newline="") as output:
        writer = None
        for manifold in ("sphere", "torus"):
            for n in args.sizes:
                for seed in args.seeds:
                    row = check_batch(manifold, n, args.slices, seed)
                    if writer is None:
                        writer = csv.DictWriter(output, fieldnames=row)
                        writer.writeheader()
                    writer.writerow(row)
                    output.flush()


if __name__ == "__main__":
    main()
