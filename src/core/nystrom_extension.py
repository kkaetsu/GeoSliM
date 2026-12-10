"""Nystrom拡張による微分可能な固有関数評価

正規化グラフLaplacian L_sym = I - D^{-1/2}WD^{-1/2} の固有ベクトルを、
ambient空間の任意の連続点に拡張する。

正規化重み行列 W_sym = D^{-1/2}WD^{-1/2} の固有ベクトル v_k に対して:
    W_sym v_k = mu_k v_k  (mu_k = 1 - lambda_k)

Nystrom拡張公式:
    v_k(x) = (1/mu_k) * (1/sqrt(d(x))) * sum_i [K(x,x_i)/sqrt(d_i)] * v_k(x_i)

ここで:
    K(x,y) = exp(-||x-y||^2 / (2*sigma^2))  (グラフ構築と同じカーネル)
    d(x) = sum_i K(x, x_i)                    (新しい点のカーネル次数)
    d_i = 既知のグラフノード次数

グラフノード x_j で評価すると v_k(x_j) を正確に復元する（Nystromの整合性）。

特性:
- 純JAX演算 → jax.grad / jax.jit 完全対応
- 速度場の勾配計算（Flow Matching訓練ループ）に使用可能
- 計算量: O(M * N * (d + K))

参考:
- Bengio et al. (2004): Out-of-sample extensions for LLE, Isomap, ...
- Williams & Seeger (2000): Using the Nystrom method to speed up kernel machines
- von Luxburg (2007): A Tutorial on Spectral Clustering
"""

import jax.numpy as jnp


def nystrom_eigenfunctions(
    query_points: jnp.ndarray,
    graph_nodes: jnp.ndarray,
    eigenvectors: jnp.ndarray,
    eigenvalues: jnp.ndarray,
    sigma: float,
    degrees: jnp.ndarray = None,
) -> jnp.ndarray:
    """Nystrom拡張で正規化Laplacian固有関数を任意の連続点に評価

    正規化重み行列 W_sym = D^{-1/2}WD^{-1/2} の固有ベクトル v_k を
    新しい点 x に拡張する:
        v_k(x) = (1/mu_k) * (1/sqrt(d(x))) * sum_i [K(x,x_i)/sqrt(d_i)] * v_k(x_i)

    mu_k = 1 - lambda_k (Laplacian固有値からの変換)

    Args:
        query_points: (M, d) 評価したい点（任意の連続座標）
        graph_nodes: (N, d) グラフノード座標
        eigenvectors: (N, K) 正規化Laplacianの固有ベクトル
        eigenvalues: (K,) Laplacian固有値（lambda_0=0 除外済み前提）
        sigma: ガウシアンカーネル帯域幅（グラフ構築時と同じ値）
        degrees: (N,) グラフノードの次数。Noneの場合はカーネル行列から計算。

    Returns:
        phi: (M, K) 各クエリ点での固有関数値
    """
    # 距離の二乗: (M, N)
    # ||q - n||^2 = ||q||^2 - 2*q@n^T + ||n||^2
    q_sq = jnp.sum(query_points ** 2, axis=1, keepdims=True)  # (M, 1)
    n_sq = jnp.sum(graph_nodes ** 2, axis=1, keepdims=True)  # (N, 1)
    dists_sq = q_sq - 2.0 * query_points @ graph_nodes.T + n_sq.T  # (M, N)

    # ガウシアンカーネル: K(x, x_i) = exp(-||x - x_i||^2 / (2*sigma^2))
    K_matrix = jnp.exp(-dists_sq / (2.0 * sigma ** 2))  # (M, N)

    # グラフノードの次数: d_i = sum_j W_{ij}
    # degreesが提供されていない場合はカーネル行列から推定
    if degrees is None:
        degrees = jnp.sum(K_matrix, axis=0)  # (N,) — 近似値
    d_inv_sqrt = 1.0 / jnp.sqrt(jnp.maximum(degrees, 1e-15))  # (N,)

    # K(x, x_i) / sqrt(d_i) を計算
    K_normalized_cols = K_matrix * d_inv_sqrt[None, :]  # (M, N)

    # sum_i [K(x,x_i)/sqrt(d_i)] * v_k(x_i)  →  K_normalized_cols @ eigenvectors
    weighted_sum = K_normalized_cols @ eigenvectors  # (M, K)

    # d(x) = sum_i K(x, x_i)  (新しい点のカーネル次数)
    d_query = jnp.sum(K_matrix, axis=1, keepdims=True)  # (M, 1)
    d_query_inv_sqrt = 1.0 / jnp.sqrt(jnp.maximum(d_query, 1e-15))  # (M, 1)

    # mu_k = 1 - lambda_k (正規化重み行列の固有値)
    mu_k = jnp.maximum(1.0 - eigenvalues, 1e-10)  # (K,)

    # v_k(x) = (1/mu_k) * (1/sqrt(d(x))) * weighted_sum
    phi = d_query_inv_sqrt * weighted_sum / mu_k[None, :]  # (M, K)

    return phi
