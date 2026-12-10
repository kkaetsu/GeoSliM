"""S^{d-1} の Laplace-Beltrami 固有値計算

S^{d-1} 上の球面調和関数の固有値は λ_ℓ = ℓ(ℓ + d - 2)。
degree ℓ の重複度は N(d, ℓ) = C(ℓ+d-1, d-1) - C(ℓ+d-3, d-1)。
初期化時に1回呼ばれるだけなので、numpy/mathで実装（JIT不要）。
"""

from math import comb

import jax.numpy as jnp


def _multiplicity(d: int, ell: int) -> int:
    """S^{d-1} 上の degree ℓ の球面調和関数の重複度を返す。

    N(d, ℓ) = C(ℓ+d-1, d-1) - C(ℓ+d-3, d-1)
    ただし C(n, k) = 0 if n < 0（math.combはn<0でValueErrorを投げるため明示的にガード）。
    """
    n1 = ell + d - 1
    n2 = ell + d - 3
    # math.comb(n, k) は n < 0 で ValueError を投げるため、0 で置換
    return comb(n1, d - 1) - (comb(n2, d - 1) if n2 >= 0 else 0)


def compute_sphere_eigenvalues_sd(d: int, n_eigenfunctions: int) -> jnp.ndarray:
    """S^{d-1} の Laplace-Beltrami 固有値を K 個返す（重複度込み、昇順）。

    固有値: λ_ℓ = ℓ(ℓ + d - 2),  ℓ = 0, 1, 2, ...
    重複度: N(d, ℓ) = C(ℓ+d-1, d-1) - C(ℓ+d-3, d-1)

    Args:
        d: 埋め込み次元（S^{d-1} の ambient dimension）
        n_eigenfunctions: 返す固有値の数 K（重複度込み）

    Returns:
        eigenvalues: (K,) 昇順ソート済み
    """
    eigenvalues = []
    ell = 0
    while len(eigenvalues) < n_eigenfunctions:
        lam = float(ell * (ell + d - 2))
        mult = _multiplicity(d, ell)
        eigenvalues.extend([lam] * mult)
        ell += 1
    return jnp.array(eigenvalues[:n_eigenfunctions])
