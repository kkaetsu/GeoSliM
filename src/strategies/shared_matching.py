"""共有マッチング関数

複数の戦略で使われるマッチングアルゴリズムを独立関数として提供する。

含まれる関数:
- build_transport_plan_from_matchings: K方向のマッチングから輸送行列を構築（vectorized scatter）
- sparse_exact_projection_matching: 平均 plan の Birkhoff 頂点射影を疎完全マッチングで解く
- sparse_parallel_auction_matching: 固定長 sparse parallel auction + eps-scaling による GPU 向き全単射抽出
- compute_ambient_cost: マッチングのambient空間コスト計算（スライス戦略用）
- resolve_collisions_argmax: argmax再選択による衝突解消（MIN用）
- greedy_argmax_matching: 輸送計画から貪欲法で重複なしマッチング抽出
- gumbel_greedy_matching: Gumbel-Max trick + greedy argmax による確率的全単射マッチング
- rejection_sampling_matching: リジェクションサンプリングによるO(N log N)期待マッチング
- sample_initial_categorical: 輸送行列からカテゴリカルサンプリング
- select_initial_argmax: 輸送行列からargmax選択

JIT互換でない関数は個別に明記する。
"""

from functools import partial

import jax
import jax.numpy as jnp
import jax.random as random
import numpy as np
from core.constants import (
    ZERO_ROW_THRESHOLD,
    SCORE_COMPARISON_TOLERANCE,
    LOG_PROB_EPSILON,
)


DEFAULT_AUCTION_EPS_PHASES = 6
DEFAULT_AUCTION_EPS_DECAY = 4.0
DEFAULT_AUCTION_ROUND_MULTIPLIER = 2
DEFAULT_AUCTION_MIN_EPS = 1e-6


# =============================================================================
# 輸送行列構築（vectorized scatter）
# =============================================================================


def torus_pairwise_dist_sq(
    source: jnp.ndarray,
    matched_target: jnp.ndarray,
) -> jnp.ndarray:
    """トーラス測地線距離²をペアワイズ（同一インデックス同士）に計算.

    T^d上の2点間の測地線距離²: ||log_x(y)||² = Σ arctan2(sin(y-x), cos(y-x))²

    Args:
        source: (N, d) ソース点群 on [0, 2π)^d
        matched_target: (N, d) マッチ済みターゲット点群 on [0, 2π)^d

    Returns:
        (N,) 各ペアの測地線距離²
    """
    log_vecs = jnp.arctan2(
        jnp.sin(matched_target - source),
        jnp.cos(matched_target - source),
    )
    return jnp.sum(log_vecs ** 2, axis=-1)


def sphere_pairwise_dist_sq(
    source: jnp.ndarray,
    matched_target: jnp.ndarray,
) -> jnp.ndarray:
    """球面測地線距離²をペアワイズ（同一インデックス同士）に計算.

    S^d上の2点間の測地線距離²: arccos(⟨x,y⟩)²

    Args:
        source: (N, d) ソース点群 on S^{d-1}
        matched_target: (N, d) マッチ済みターゲット点群 on S^{d-1}

    Returns:
        (N,) 各ペアの測地線距離²
    """
    dots = jnp.sum(source * matched_target, axis=-1)  # (N,)
    return jnp.arccos(jnp.clip(dots, -1.0, 1.0)) ** 2


@jax.jit
def greedy_argmax_matching(
    transport_plan: jnp.ndarray
) -> jnp.ndarray:
    """輸送計画から貪欲法で重複なしマッチングを抽出

    確信度（行の最大値）が高いソースから順に、
    未使用ターゲットの中で最大確率のものを割り当てる。

    Args:
        transport_plan: (n, n) 正方輸送計画行列

    Returns:
        matching: (n,) 重複なしマッチング
    """
    n = transport_plan.shape[0]

    # 確信度（行の最大確率）が高いソースから順に割り当てることで品質を保証
    row_max_probs = jnp.max(transport_plan, axis=1)
    sources_by_confidence = jnp.argsort(-row_max_probs)

    def body_fun(i, carry):
        matching, used_targets = carry
        source_idx = sources_by_confidence[i]
        source_probs = transport_plan[source_idx]

        # 使用済みターゲットをマスクし、利用可能なターゲットから最大確率を選択
        available_target_probs = jnp.where(used_targets, -jnp.inf, source_probs)
        target_idx = jnp.argmax(available_target_probs)

        matching = matching.at[source_idx].set(target_idx)
        used_targets = used_targets.at[target_idx].set(True)
        return (matching, used_targets)

    init_matching = jnp.zeros(n, dtype=jnp.int32)
    init_used = jnp.zeros(n, dtype=jnp.bool_)

    final_matching, _ = jax.lax.fori_loop(0, n, body_fun, (init_matching, init_used))
    return final_matching
