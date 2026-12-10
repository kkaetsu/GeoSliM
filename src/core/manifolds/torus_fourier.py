"""T^d上のフーリエ基底

T^dのLaplace固有関数はフーリエ基底 {cos(n*x), sin(n*x)}。
固有値: lambda = sum(n_i^2) (n in Z^d)。
T^2の場合: {1, cos(x1), sin(x1), cos(x2), sin(x2), cos(2*x1), ...}

正規化: 1/sqrt((2*pi)^d) をかけて直交正規基底にする。
定数関数は1つ、各非零周波数ベクトルnに対しcos/sinの2つ。
"""

import heapq
import itertools

import jax.numpy as jnp
import numpy as np


def _enumerate_frequency_vectors(dim: int, n_eigenfunctions: int):
    """固有値lambda昇順でK個の基底を列挙する。

    ヒープで固有値の小さい順に周波数ベクトルを探索する。
    高次元(d>=3)でも組み合わせ爆発せず、必要数だけ生成する。

    各基底は (freq_vector, basis_type, eigenvalue) のタプル:
    - freq_vector: (n_1, ..., n_d) in Z^d
    - basis_type: 'const', 'cos', 'sin'

    n=(0,...,0) -> 定数1個, n != 0 -> cos/sinの2個。
    """
    # ヒープ: (lambda, freq_vector) で管理
    # 初期: n=(0,...,0), lambda=0
    # 各ベクトルから、1つの成分を+1/-1した隣接ベクトルを探索
    heap = [(0, tuple([0] * dim))]
    visited = {tuple([0] * dim)}
    results = []

    while len(results) < n_eigenfunctions:
        if not heap:
            raise ValueError(
                f"探索空間を使い果たしました。{n_eigenfunctions}個の基底を生成できません。"
            )
        lam, n_vec = heapq.heappop(heap)
        n_arr = np.array(n_vec)

        if np.all(n_arr == 0):
            # 定数関数: 1個
            results.append((n_vec, "const", lam))
        else:
            # n と -n は同じ cos/sin 関数を生成する
            # canonical form: 辞書順で最初の非零成分が正
            first_nonzero = n_arr[n_arr != 0][0]
            if first_nonzero > 0:
                results.append((n_vec, "cos", lam))
                results.append((n_vec, "sin", lam))

        # 隣接ベクトルをヒープに追加
        for i in range(dim):
            for delta in (+1, -1):
                neighbor = list(n_vec)
                neighbor[i] += delta
                neighbor_tuple = tuple(neighbor)
                if neighbor_tuple not in visited:
                    visited.add(neighbor_tuple)
                    neighbor_lam = sum(c * c for c in neighbor)
                    heapq.heappush(heap, (neighbor_lam, neighbor_tuple))

    return results[:n_eigenfunctions]


def compute_torus_eigenfunctions(
    points: jnp.ndarray, dim: int, n_eigenfunctions: int
) -> jnp.ndarray:
    """T^d上の点でのフーリエ基底値を計算する。

    正規化: 1/sqrt((2*pi)^d) で、直交正規基底になる。
    定数: 1/sqrt((2*pi)^d)
    cos: sqrt(2)/sqrt((2*pi)^d) * cos(n*x)
    sin: sqrt(2)/sqrt((2*pi)^d) * sin(n*x)

    Args:
        points: (N, d) [0, 2*pi)^d上の点
        dim: d 次元数
        n_eigenfunctions: K 必要な固有関数数

    Returns:
        (N, K) 各点でのフーリエ基底値
    """
    bases = _enumerate_frequency_vectors(dim, n_eigenfunctions)
    # log-domain計算: (2π)^dim は dim>709 で float64 overflow するため
    # 1/sqrt((2π)^d) = exp(-d/2 * log(2π))
    volume_factor = jnp.exp(-0.5 * dim * jnp.log(2 * jnp.pi))

    columns = []
    for freq_vec, basis_type, _ in bases:
        n_arr = jnp.array(freq_vec, dtype=points.dtype)
        # n * x: 内積 (N,)
        dot = points @ n_arr

        if basis_type == "const":
            col = jnp.ones(points.shape[0]) * volume_factor
        elif basis_type == "cos":
            col = jnp.sqrt(2.0) * volume_factor * jnp.cos(dot)
        else:  # sin
            col = jnp.sqrt(2.0) * volume_factor * jnp.sin(dot)
        columns.append(col)

    return jnp.stack(columns, axis=-1)


def compute_torus_eigenvalues(dim: int, n_eigenfunctions: int) -> jnp.ndarray:
    """フーリエ基底の固有値を返す。

    Returns:
        (K,) lambda = sum(n_i^2) の昇順配列
    """
    bases = _enumerate_frequency_vectors(dim, n_eigenfunctions)
    eigenvalues = [lam for _, _, lam in bases]
    return jnp.array(eigenvalues)
