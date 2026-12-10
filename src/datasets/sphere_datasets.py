"""Sampling and concentration calibration for spherical vMF mixtures."""
import jax
import jax.numpy as jnp
from jax import random
import numpy as np
import scipy.special


def _sample_sphere_uniform(n_samples: int, key: jax.Array, dim: int = 3) -> jnp.ndarray:
    """S^{dim-1}上の一様サンプリング

    正規分布からサンプリングし、正規化することでS^{dim-1}上の一様分布を得る。

    Args:
        n_samples: サンプル数
        key: JAX PRNGKey
        dim: 埋め込み次元（S^{dim-1}上のサンプル）
    """
    points = jax.random.normal(key, shape=(n_samples, dim))
    norms = jnp.linalg.norm(points, axis=1, keepdims=True)
    return points / norms


def _sample_w_single(key: jax.Array, b: float, x0: float, c: float,
                     kappa: float, dim: int) -> float:
    """Wood (1994) rejection sampling: 単一のwをサンプリング

    Beta分布からzを提案し、受理条件を満たすまで繰り返す。

    Args:
        key: JAX PRNGKey
        b, x0, c: Wood (1994) パラメータ
        kappa: vMF集中度
        dim: 埋め込み次元
    """
    def cond_fn(state):
        _, _, accepted = state
        return ~accepted

    def body_fn(state):
        key, w, _ = state
        key, key_z, key_u = random.split(key, 3)
        z = random.beta(key_z, (dim - 1) / 2, (dim - 1) / 2)
        w = (1 - (1 + b) * z) / (1 - (1 - b) * z)
        u = random.uniform(key_u)
        log_accept = kappa * w + (dim - 1) * jnp.log(1 - x0 * w) - c
        accepted = log_accept >= jnp.log(u)
        return key, w, accepted

    _, w, _ = jax.lax.while_loop(cond_fn, body_fn, (key, 0.0, False))
    return w


def _rotate_to_mu(samples: jnp.ndarray, mu: jnp.ndarray, dim: int) -> jnp.ndarray:
    """Householder変換でe_d=[0,...,0,1]方向のサンプルをmu方向に回転

    Args:
        samples: (N, dim) canonical方向のサンプル
        mu: (dim,) 目標方向（単位ベクトル）
        dim: 埋め込み次元
    """
    e_d = jnp.zeros(dim).at[-1].set(1.0)

    # Householder反射ベクトル
    u = e_d - mu
    u_norm = jnp.linalg.norm(u)
    u = u / jnp.maximum(u_norm, 1e-10)

    # H @ x = x - 2(u^T x)u
    def rotate_single(x):
        return x - 2 * jnp.dot(u, x) * u

    is_close_to_e_d = jnp.allclose(mu, e_d, atol=1e-6)
    is_close_to_neg = jnp.allclose(mu, -e_d, atol=1e-6)

    return jax.lax.cond(
        is_close_to_e_d,
        lambda _: samples,
        lambda _: jax.lax.cond(
            is_close_to_neg,
            lambda __: -samples,
            lambda __: jax.vmap(rotate_single)(samples),
            None,
        ),
        None,
    )


def sample_vmf_sd(key: jax.Array, mu: jnp.ndarray, kappa: float,
                  n_samples: int) -> jnp.ndarray:
    """von Mises-Fisher分布からS^{dim-1}上のサンプルを生成

    Wood (1994) rejection sampling algorithm.
    dim = mu.shape[0] から自動推定。

    Args:
        key: JAX PRNGKey
        mu: 平均方向ベクトル (dim,)、ノルム1
        kappa: 集中度パラメータ（大きいほど集中）
        n_samples: サンプル数

    Returns:
        samples: (n_samples, dim) S^{dim-1}上のサンプル
    """
    dim = mu.shape[0]
    mu = mu / jnp.linalg.norm(mu)

    # Wood (1994) パラメータ
    b = (-2 * kappa + jnp.sqrt(4 * kappa**2 + (dim - 1)**2)) / (dim - 1)
    x0 = (1 - b) / (1 + b)
    c = kappa * x0 + (dim - 1) * jnp.log(1 - x0**2)

    # Step 1: rejection samplingでwをサンプリング（vmap並列化）
    key, key_w = random.split(key)
    w_keys = random.split(key_w, n_samples)
    ws = jax.vmap(lambda k: _sample_w_single(k, b, x0, c, kappa, dim))(w_keys)

    # Step 2: S^{dim-2}上の一様ランダム方向vを生成
    key, key_v = random.split(key)
    v_keys = random.split(key_v, n_samples)
    v_raw = jax.vmap(lambda k: random.normal(k, (dim - 1,)))(v_keys)
    v = v_raw / jnp.linalg.norm(v_raw, axis=-1, keepdims=True)

    # Step 3: canonical方向 (e_d=[0,...,0,1]) のサンプルを構成
    # x = [sqrt(1-w^2) * v, w]
    sqrt_term = jnp.sqrt(jnp.maximum(1 - ws**2, 0.0))
    samples_canonical = jnp.concatenate(
        [v * sqrt_term[:, None], ws[:, None]], axis=1
    )

    # Step 4: Householder変換でmu方向に回転
    return _rotate_to_mu(samples_canonical, mu, dim)


def sample_vmf_mixture_sd(
    key: jax.Array,
    n_samples: int,
    dim: int,
    n_mixtures: int,
    kappa: float,
    *,
    return_centers: bool = False,
) -> jnp.ndarray | tuple[jnp.ndarray, jnp.ndarray]:
    """vMF混合分布からS^{dim-1}上のサンプルを生成

    各混合成分は等確率。成分の平均方向はS^{dim-1}上の一様ランダム。

    Args:
        key: JAX PRNGKey
        n_samples: サンプル数
        dim: 埋め込み次元（S^{dim-1}上）
        n_mixtures: 混合成分数
        kappa: 各成分の集中度
        return_centers: True の場合、生成に使った混合中心も返す

    Returns:
        return_centers=False: samples: (n_samples, dim) S^{dim-1}上のサンプル
        return_centers=True: (samples, centers)
    """
    key, key_centers, key_assign = random.split(key, 3)

    # 混合成分の平均方向をS^{dim-1}上にランダム配置
    centers = _sample_sphere_uniform(n_mixtures, key_centers, dim=dim)

    # 各サンプルの混合成分割り当て（等確率）
    assignments = random.randint(key_assign, (n_samples,), 0, n_mixtures)

    # 成分ごとにサンプリングし、割り当てに基づいて選択
    all_samples = jnp.zeros((n_samples, dim))
    for k_idx in range(n_mixtures):
        key, key_comp = random.split(key)
        mask = (assignments == k_idx)
        n_comp = jnp.sum(mask)
        # 最大n_samplesまで生成し、必要分だけ使用
        comp_samples = sample_vmf_sd(key_comp, mu=centers[k_idx], kappa=kappa,
                                     n_samples=n_samples)
        # maskでブロードキャストして上書き
        all_samples = jnp.where(mask[:, None], comp_samples, all_samples)

    if return_centers:
        return all_samples, centers
    return all_samples


def solve_kappa_for_mean_resultant_length(
    p: int, target_a: float, *, n_iters: int = 50,
) -> float:
    """mean resultant length A_p(κ)=I_{p/2}(κ)/I_{p/2-1}(κ) を target_a に合わせる κ を解く。

    Banerjee et al. (JMLR 2005) の初期推定 + Newton refinement。高次元でも
    underflow を避けるため指数スケール Bessel `scipy.special.ive` を用いる。

    Args:
        p: アンビエント次元 (S^{p-1} 上の vMF)。subsphere では p = subsphere_rank + 1。
        target_a: 目標 mean resultant length (baseline d=8,κ=200 では A≈0.9826)。
        n_iters: Newton反復回数。

    Returns:
        kappa: A_p(kappa) = target_a を満たす集中度。
    """
    a = float(target_a)
    # Banerjee et al. (2005) の初期推定: κ ≈ A(p - A²)/(1 - A²)
    kappa = a * (p - a**2) / (1.0 - a**2)

    nu = p / 2.0 - 1.0
    for _ in range(n_iters):
        # 指数スケール Bessel で A_p(κ) を安定に評価
        ak = scipy.special.ive(nu + 1.0, kappa) / scipy.special.ive(nu, kappa)
        # A_p'(κ) = 1 - A_p² - (p-1)/κ · A_p (Sra 2012)
        a_prime = 1.0 - ak**2 - (p - 1) / kappa * ak
        kappa = kappa - (ak - a) / a_prime
    return float(kappa)
