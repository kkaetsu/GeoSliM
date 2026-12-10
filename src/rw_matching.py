"""Host-sampled lattice directions and JAX circular matching on a flat torus."""
from fractions import Fraction

import jax
import jax.numpy as jnp
import numpy as np

from core.circular_ot import circular_1d_ot
from random_walk import sample_walk_characters
from strategies.torus_slice import _solve_sparse_character_min_candidates, _torus_ambient_cost_for_matching


@jax.jit
def select(x, y, indices, coefficients):
    _, permutations, costs = _solve_sparse_character_min_candidates(x, y, indices, coefficients)
    return permutations[jnp.argmin(costs)].astype(jnp.int32)


select_batch = jax.jit(jax.vmap(select))


@jax.jit
def select_phases(x, y, a, b):
    _, permutations = jax.vmap(circular_1d_ot)(a, b)
    costs = jax.vmap(lambda p: _torus_ambient_cost_for_matching(x, y, p))(permutations)
    return permutations[jnp.argmin(costs)].astype(jnp.int32)


def exact_phases(points, characters):
    period = Fraction.from_float(float(np.float32(2*np.pi)))
    coordinates = {i for ch in characters for i, _ in ch}
    columns = {i: [Fraction.from_float(float(x)) for x in points[:, i]] for i in coordinates}
    phases = [[float(sum((c*columns[i][j] for i,c in ch), Fraction(0)) % period)
               for j in range(len(points))] for ch in characters]
    return np.asarray(phases, dtype=np.float32)


def needs_exact_phases(characters):
    return any(sum(abs(c) for _,c in ch) > 2**20 for ch in characters)


def pack(characters, width):
    indices = np.zeros((len(characters), width), dtype=np.int32)
    coefficients = np.zeros_like(indices, dtype=np.float32)
    for row, character in enumerate(characters):
        for column,(coordinate, coefficient) in enumerate(character):
            indices[row,column] = coordinate
            coefficients[row,column] = coefficient
    return indices, coefficients


def key_seed(key):
    return int.from_bytes(np.asarray(jax.random.key_data(key),dtype="<u4").tobytes(),"little")


def timed_walk(x, y, seed, count):
    if x.shape != y.shape:
        raise ValueError(f"Source and target must have the same shape, got {x.shape} and {y.shape}")
    pool = sample_walk_characters(seed,count,x.shape[-1])
    if needs_exact_phases(pool):
        return select_phases(x,y,exact_phases(np.asarray(x),pool),exact_phases(np.asarray(y),pool))
    width = max(8,max(map(len,pool)))
    indices, coefficients = pack(pool,width)
    return select(x,y,jnp.asarray(indices),jnp.asarray(coefficients))


def make_matcher(count):
    def match(x,y,keys):
        if x.shape != y.shape or len(x) != len(keys):
            raise ValueError("Source, target and key batches must align")
        pools = [sample_walk_characters(key_seed(k),count,x.shape[-1]) for k in keys]
        support = max(len(ch) for pool in pools for ch in pool)
        width = max(8, 1 << (support-1).bit_length())
        rare = [needs_exact_phases(pool) for pool in pools]
        if not any(rare):
            indices, coefficients = zip(*(pack(pool,width) for pool in pools))
            return select_batch(x,y,jnp.asarray(np.stack(indices)),jnp.asarray(np.stack(coefficients)))
        matches = []
        for a,b,pool,exact in zip(x,y,pools,rare):
            if exact:
                p = select_phases(a,b,exact_phases(np.asarray(a),pool),exact_phases(np.asarray(b),pool))
            else:
                indices, coefficients = pack(pool,width)
                p = select(a,b,jnp.asarray(indices),jnp.asarray(coefficients))
            matches.append(p)
        return jnp.stack(matches)
    return match
