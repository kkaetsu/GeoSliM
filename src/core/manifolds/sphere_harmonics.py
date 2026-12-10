"""球面調和関数 Y_l^m による固有関数計算 (e3nn-jax使用)

S^2のLaplace-Beltrami固有関数は球面調和関数 Y_l^m。
固有値: lambda = l(l+1), 重複度 2l+1。
順序: lambda昇順 (l=0: 1個, l=1: 3個, l=2: 5個, ...)
"""

import jax.numpy as jnp
import e3nn_jax as e3nn


def _required_l_max(n_eigenfunctions: int) -> int:
    """K個の固有関数に必要な最大l値を求める。

    累積: sum_{l=0}^{l_max} (2l+1) = (l_max+1)^2
    (l_max+1)^2 >= K となる最小の l_max を返す。
    """
    l_max = 0
    while (l_max + 1) ** 2 < n_eigenfunctions:
        l_max += 1
    return l_max


def _build_irreps_string(l_max: int) -> str:
    """e3nn-jax用のirreps文字列を構築する。

    l偶数 -> 'e' (even parity), l奇数 -> 'o' (odd parity)
    例: l_max=2 -> '1x0e+1x1o+1x2e'
    """
    parts = []
    for l in range(l_max + 1):
        parity = "e" if l % 2 == 0 else "o"
        parts.append(f"1x{l}{parity}")
    return "+".join(parts)


def compute_sphere_eigenfunctions(
    points_s2: jnp.ndarray, n_eigenfunctions: int
) -> jnp.ndarray:
    """S^2上の点での球面調和関数値を計算する。

    e3nn-jaxの'integral'正規化を使用し、直交正規基底を得る:
    integral Y_l^m * Y_l'^m' dOmega = delta_{ll'} delta_{mm'}

    Args:
        points_s2: (N, 3) S^2上の点（単位球面上）
        n_eigenfunctions: K 必要な固有関数数

    Returns:
        (N, K) 各点での固有関数値
    """
    l_max = _required_l_max(n_eigenfunctions)
    irreps_str = _build_irreps_string(l_max)

    # e3nn-jax: normalize=True で入力を正規化、normalization='integral' で直交正規基底
    result = e3nn.spherical_harmonics(
        irreps_str, points_s2, normalize=True, normalization="integral"
    )

    # (l_max+1)^2 >= K なので、K個に切り詰める
    return result.array[:, :n_eigenfunctions]


def compute_sphere_eigenvalues(n_eigenfunctions: int) -> jnp.ndarray:
    """球面調和関数の固有値を返す。

    l次の球面調和関数の固有値は lambda = l(l+1)、重複度は 2l+1。

    Returns:
        (K,) lambda = l(l+1) の昇順配列
    """
    l_max = _required_l_max(n_eigenfunctions)
    eigenvalues = []
    for l in range(l_max + 1):
        lam = float(l * (l + 1))
        eigenvalues.extend([lam] * (2 * l + 1))
    return jnp.array(eigenvalues[:n_eigenfunctions])
