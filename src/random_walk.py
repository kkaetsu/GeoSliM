"""Geometrically stopped symmetric lattice walks, made primitive.

The ideal law has full support on canonical primitive integer vectors.
Python integers and extending geometric draws impose no hard numeric caps;
seeded Random is a finite-state reproducible approximation to ideal randomness.
"""
import random
from torus_full_support import geometric_half, primitive


def random_walk_character(rng, dim, diagnostics=None):
    if dim < 1:
        raise ValueError('Positive dimension required')
    while True:
        steps = geometric_half(rng)
        entries = {}
        for _ in range(steps):
            index = rng.randrange(dim)
            sign = 1 if rng.getrandbits(1) else -1
            entries[index] = entries.get(index, 0) + sign
        if diagnostics is not None:
            diagnostics['attempts'] += 1
            diagnostics['steps'] += steps
        if any(entries.values()):
            return primitive(entries.items())
        if diagnostics is not None:
            diagnostics['zero_rejections'] += 1


def sample_walk_characters(seed, count, dim, diagnostics=None):
    if dim < 1 or count < 1:
        raise ValueError('Positive dimension and count required')
    rng = random.Random(int(seed))
    return [random_walk_character(rng, dim, diagnostics) for _ in range(count)]
