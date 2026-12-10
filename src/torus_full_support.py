import math
from fractions import Fraction

def geometric_half(rng):
    """Positive geometric(1/2), extending beyond each 64-bit block as needed."""
    offset = 0
    while True:
        word = rng.getrandbits(64)
        if word:
            return offset + (word & -word).bit_length()
        offset += 64


def primitive(entries):
    entries = sorted((int(i), int(c)) for i, c in entries if c)
    if not entries:
        raise ValueError('A character must be nonzero')
    if len({i for i, _ in entries}) != len(entries):
        raise ValueError('Character indices must be distinct')
    divisor = math.gcd(*(c for _, c in entries))
    sign = 1 if entries[0][1] > 0 else -1
    return tuple((i, sign * c // divisor) for i, c in entries)


def exact_float_phases_degrees(points, characters):
    """Exact modulo of supplied binary-float coordinates, then round to float.

    Rare large-integer path. No loss from multiplying a huge integer by a
    binary float; this does not recover unknown real-valued measurements.
    """
    rational = [[Fraction.from_float(float(v)) for v in row] for row in points]
    return [[float(sum((c * row[i] for i, c in m), Fraction(0)) % 360)
             for row in rational] for m in characters]
