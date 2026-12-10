"""スペクトル重み計算モジュール

Laplace-Beltrami固有値に基づくスペクトル重み関数を提供。
- biharmonic: α(λ) = 1/λ²
- diffusion: α(λ) = exp(-2τλ)
- commute_time: α(λ) = 1/λ
- uniform: α(λ) = 1
- triharmonic: α(λ) = 1/λ³
- linear: α(λ) = λ
"""

from functools import partial
import jax
import jax.numpy as jnp

from core.constants import EIGENVALUE_ZERO_THRESHOLD


@partial(jax.jit, static_argnames=("weight_type",))
def compute_spectral_weights(
    eigenvalues: jnp.ndarray,
    weight_type: str = "biharmonic",
    tau: float = 1.0
) -> jnp.ndarray:
    """スペクトル重みを計算（文字列版、JIT最適化）

    Args:
        eigenvalues: 固有値 (K,)
        weight_type: 重み関数タイプ
        tau: 拡散時間パラメータ（diffusionのみ使用）

    Returns:
        weights: 重み (K,)
    """
    if weight_type == "biharmonic":
        safe_eigvals = jnp.maximum(eigenvalues, EIGENVALUE_ZERO_THRESHOLD)
        weights = 1.0 / (safe_eigvals ** 2)
        weights = jnp.where(eigenvalues > EIGENVALUE_ZERO_THRESHOLD, weights, 0.0)
    elif weight_type == "diffusion":
        # Coifman & Lafon 2006 p.10: "ψ₀ is constant, we have omitted the term corresponding to l=0"
        # λ=0（定数固有関数）を除外する。biharmonic / commute_time と同様のガード。
        weights = jnp.where(
            eigenvalues > EIGENVALUE_ZERO_THRESHOLD,
            jnp.exp(-2 * tau * eigenvalues),
            0.0,
        )
    elif weight_type in ("commute_time", "commutetime"):
        # FMOGG準拠: "commutetime" (アンダースコアなし) もサポート
        safe_eigvals = jnp.maximum(eigenvalues, EIGENVALUE_ZERO_THRESHOLD)
        weights = 1.0 / safe_eigvals
        weights = jnp.where(eigenvalues > EIGENVALUE_ZERO_THRESHOLD, weights, 0.0)
    elif weight_type == "triharmonic":
        safe_eigvals = jnp.maximum(eigenvalues, EIGENVALUE_ZERO_THRESHOLD)
        weights = 1.0 / (safe_eigvals ** 3)
        weights = jnp.where(eigenvalues > EIGENVALUE_ZERO_THRESHOLD, weights, 0.0)
    elif weight_type == "linear":
        weights = jnp.maximum(eigenvalues, 0.0)
    elif weight_type == "uniform":
        weights = jnp.ones_like(eigenvalues)
    else:
        raise ValueError(
            f"Unknown weight_type: '{weight_type}'. "
            f"Valid: biharmonic, diffusion, commute_time, commutetime, triharmonic, linear, uniform"
        )

    return weights
