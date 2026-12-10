"""CFM損失関数。

RCFM (Riemannian Conditional Flow Matching) の損失計算を提供する。
FMOGG準拠: 次元正規化を常に適用。

多様体別:
- mesh: ユークリッドL2/dim（外部でproju済み）
- sphere: 接空間射影後L2/dim
- torus: 通常L2/dim（flat metric）
"""

from functools import partial

import jax
import jax.numpy as jnp

from core.manifolds.sphere import proju


@partial(jax.jit, static_argnames=("dim",))
def compute_rcfm_loss(
    v_pred: jnp.ndarray,
    v_target: jnp.ndarray,
    dim: int = 3,
) -> jnp.ndarray:
    """RCFM損失を計算する（FMOGG準拠、mesh用）。

    FMOGG実装 (model_pl.py:615):
        return self.manifold.inner(x_t, diff, diff).mean() / self.dim

    Args:
        v_pred: 予測速度 (batch_size, dim)
        v_target: ターゲット速度 (batch_size, dim)
        dim: 次元数。正規化に使用。

    Returns:
        損失値（スカラー）。mean(||v_pred - v_target||²) / dim
    """
    sq_error = jnp.sum((v_pred - v_target) ** 2, axis=-1)  # (B,)
    loss = jnp.mean(sq_error) / dim
    return loss


@partial(jax.jit, static_argnames=("dim",))
def compute_rcfm_loss_sphere(
    v_pred: jnp.ndarray,
    v_target: jnp.ndarray,
    x_t: jnp.ndarray,
    dim: int = 3,
) -> jnp.ndarray:
    """S^2用RCFM損失（接空間射影後L2/dim）。

    v_pred, v_targetをx_tの接空間に射影してからL2距離を計算。

    Args:
        v_pred: 予測速度 (B, 3)
        v_target: ターゲット速度 (B, 3)
        x_t: S^2上の点 (B, 3)
        dim: 次元数（正規化用）

    Returns:
        損失値（スカラー）
    """
    v_pred_proj = proju(x_t, v_pred)
    v_target_proj = proju(x_t, v_target)
    sq_error = jnp.sum((v_pred_proj - v_target_proj) ** 2, axis=-1)
    return jnp.mean(sq_error) / dim


@partial(jax.jit, static_argnames=("dim",))
def compute_rcfm_loss_torus(
    v_pred: jnp.ndarray,
    v_target: jnp.ndarray,
    dim: int = 2,
) -> jnp.ndarray:
    """T^d用RCFM損失（通常L2/dim）。

    v_targetはlog_mapで一度だけbranch選択済み → 通常L2。
    flat torusの接空間射影は恒等変換のため、compute_rcfm_lossと同一。

    Args:
        v_pred: 予測速度 (B, d)
        v_target: ターゲット速度 (B, d)
        dim: 次元数（正規化用）

    Returns:
        損失値（スカラー）
    """
    sq_error = jnp.sum((v_pred - v_target) ** 2, axis=-1)
    return jnp.mean(sq_error) / dim
