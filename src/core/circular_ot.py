"""円周1D最適輸送モジュール.

等重みN点の円周OTでは、最適解は必ず cyclic shift σ_k: i → (i+k) mod N の形を取る
（Delon, Salomon & Sobolevski, 2010, "Fast Transport Optimization for Monge Costs
on the Circle"）。候補はN個のみ。

このモジュールは、スライス手法で使う default と複数の比較用エントリポイントを提供する。

1. circular_1d_ot（デフォルト）:
   - A100 benchmark で採用した coarse-to-fine hard matching 版
   - coarse_shifts=256, top_k=4, refine_radius=16, subsample_stride=2
   - slice method 側で明示的な solver 指定がない場合はこの設定を用いる

2. circular_1d_ot_binary_search:
   - 旧 default の fixed-iteration binary-search 実装

3. circular_1d_ot_cyclic_exact:
   - 全N個の cyclic shift を列挙する exact helper
   - 計算量: O(N^2)
   - exact optimality が必要な検証や参照用途向け

4. circular_1d_ot_cyclic_chunked:
   - 全 cyclic shift を chunk ごとに評価する exact helper
   - 計算量は O(N^2) のままだが、追加メモリを O(chunk_size × N) に抑える

5. circular_1d_ot_binary_refine:
   - fixed-iteration binary search の推定 shift の近傍だけ exact に再評価する
   - Delon 型探索の速度と cyclic exact の直接コスト評価を合わせた実用 hybrid

6. circular_1d_ot_coarse_refine:
   - coarse grid で shift を間引き評価し、上位候補の近傍だけ全点で再評価する
   - A100 で多数方向を vmap するための gather/reduce 中心の approximate hard matching

7. circular_w1_level_median_cost / linear_circular_ot_uniform_cost:
   - matching を返さない cost-only baseline
   - W2 coupling solver と同列には使わず、速度・相関比較用に用いる

コスト定義:
  W2^2 = (1/N) Σ_i min(|u_i - v_{σ(i)}|, 2π - |u_i - v_{σ(i)}|)^2
  ここで u, v はソート済み角度、σ は cyclic shift。
"""

import math
from functools import partial

import jax
import jax.numpy as jnp
from jax import lax


# 数値安定性のための定数（fixed-iteration binary-search版で使用）
_EPS_DERIVATIVE = 1e-6

DEFAULT_COARSE_SHIFTS = 256
DEFAULT_TOP_K = 4
DEFAULT_REFINE_RADIUS = 16
DEFAULT_SUBSAMPLE_STRIDE = 2


@jax.jit
def circular_distance(angle1: jnp.ndarray, angle2: jnp.ndarray) -> jnp.ndarray:
    """円周上の最短距離.

    Args:
        angle1, angle2: 角度 ∈ [0, 2pi)
    Returns:
        最短距離 ∈ [0, pi]
    """
    diff = jnp.abs(angle1 - angle2)
    return jnp.minimum(diff, 2 * jnp.pi - diff)


def _matching_from_sorted_shift(
    source_order: jnp.ndarray,
    target_order: jnp.ndarray,
    shift: jnp.ndarray,
) -> jnp.ndarray:
    """ソート順の cyclic shift から元インデックス上の matching を復元する."""
    n = source_order.shape[0]
    source_rank = jnp.zeros(n, dtype=jnp.int32).at[source_order].set(jnp.arange(n))
    target_pos = (source_rank + shift) % n
    return target_order[target_pos]


# =============================================================================
# Exact helper: Cyclic Shifts版
# =============================================================================
#
# 等重み cyclic shift 定理（Delon et al. 2010）:
#   N点の等重み円周OTの最適輸送写像は、ソート済み配列間の
#   cyclic shift σ_k: i → (i+k) mod N (k = 0, ..., N-1) のいずれか。
#   全N候補を列挙し最小コストを選択すればよい。
#
# GPU/vmap適性:
#   - 全候補のコスト計算は vmap で N方向に並列化
#   - while_loop / lax.cond 不使用 → XLAグラフが静的で小さい
#   - 外側の vmap（複数方向の同時処理）との組合せでも安定


@jax.jit
def circular_1d_ot_cyclic_exact(
    source_angles: jnp.ndarray,
    target_angles: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """円周上の1D OT exact helper（Cyclic Shifts版）.

    全N個の cyclic shift を列挙し、最小W2^2コストのシフトを選択する。
    while_loop / lax.cond を使用しないため、GPU並列化・vmap展開に最適。

    アルゴリズム:
        1. source, target を argsort でソート（元インデックスを保存）
        2. N個の全 cyclic shift k = 0, ..., N-1 のコストを一括計算:
           cost_k = (1/N) Σ_i circular_distance(u[i], v[(i+k) mod N])^2
        3. argmin で最適 shift k* を選択
        4. ソート順 → 元順序のマッチングインデックスを復元

    Args:
        source_angles: ソース角度 (N,) ∈ [0, 2pi)
        target_angles: ターゲット角度 (N,) ∈ [0, 2pi)

    Returns:
        (cost, matching):
            cost: W2^2 コスト (scalar)
            matching: マッチングインデックス (N,) int32
                matching[i] = ソース i 番目に対応するターゲットの元インデックス
    """
    n = source_angles.shape[0]

    # ソート（元インデックスを保存）
    source_order = jnp.argsort(source_angles)
    target_order = jnp.argsort(target_angles)
    source_sorted = source_angles[source_order]
    target_sorted = target_angles[target_order]

    # --- 全 N 個の cyclic shift のコストを一括計算 ---
    # shifts: (N,) = [0, 1, ..., N-1]
    shifts = jnp.arange(n)

    def cost_for_shift(k: jnp.ndarray) -> jnp.ndarray:
        """shift k のW2^2コストを計算: (1/N) Σ_i d(u[i], v[(i+k)%N])^2"""
        # jnp.roll(target_sorted, -k) は target_sorted[(i+k)%N] に対応
        target_shifted = jnp.roll(target_sorted, -k)
        dists = circular_distance(source_sorted, target_shifted)
        return jnp.mean(dists ** 2)

    # vmap で N 候補を並列計算
    all_costs = jax.vmap(cost_for_shift)(shifts)

    # 最適 shift の選択
    best_k = jnp.argmin(all_costs)
    cost = all_costs[best_k]

    # --- マッチング復元 ---
    # source_rank[j] = 元インデックス j のソート後位置
    source_rank = jnp.zeros(n, dtype=jnp.int32).at[source_order].set(jnp.arange(n))

    # matching[j] = target_order[(source_rank[j] + best_k) % n]
    target_pos = (source_rank + best_k) % n
    matching = target_order[target_pos]

    return cost, matching


@partial(jax.jit, static_argnames=("chunk_size",))
def circular_1d_ot_cyclic_chunked(
    source_angles: jnp.ndarray,
    target_angles: jnp.ndarray,
    chunk_size: int = 64,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """円周上の1D OT exact helper（chunked cyclic shifts版）.

    `circular_1d_ot_cyclic_exact` と同じ全 cyclic shift 最小化を行うが、
    一度に `chunk_size` 個の shift だけを評価する。大きな N で vmap 版の
    `(N, N)` 中間配列が重い場合の参照実装である。

    Args:
        source_angles: ソース角度 (N,) ∈ [0, 2pi)
        target_angles: ターゲット角度 (N,) ∈ [0, 2pi)
        chunk_size: 一度に評価する shift 数（static）

    Returns:
        `(cost, matching)`。cost と matching は cyclic exact と同じ定義。
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    n = source_angles.shape[0]
    n_chunks = int(math.ceil(n / chunk_size))

    source_order = jnp.argsort(source_angles)
    target_order = jnp.argsort(target_angles)
    source_sorted = source_angles[source_order]
    target_sorted = target_angles[target_order]
    positions = jnp.arange(n)
    local_offsets = jnp.arange(chunk_size, dtype=jnp.int32)

    def chunk_costs(chunk_idx: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        shifts = chunk_idx.astype(jnp.int32) * chunk_size + local_offsets
        valid = shifts < n
        target_positions = (positions[None, :] + shifts[:, None]) % n
        target_shifted = target_sorted[target_positions]
        dists = circular_distance(source_sorted[None, :], target_shifted)
        costs = jnp.mean(jnp.square(dists), axis=1)
        costs = jnp.where(valid, costs, jnp.inf)
        return costs, shifts

    def loop_body(chunk_idx: jnp.ndarray, state: tuple[jnp.ndarray, jnp.ndarray]):
        best_cost, best_shift = state
        costs, shifts = chunk_costs(chunk_idx)
        local_argmin = jnp.argmin(costs)
        local_cost = costs[local_argmin]
        local_shift = shifts[local_argmin]
        improve = local_cost < best_cost
        return (
            jnp.where(improve, local_cost, best_cost),
            jnp.where(improve, local_shift, best_shift),
        )

    init_state = (
        jnp.array(jnp.inf, dtype=source_angles.dtype),
        jnp.array(0, dtype=jnp.int32),
    )
    cost, best_k = lax.fori_loop(0, n_chunks, loop_body, init_state)
    matching = _matching_from_sorted_shift(source_order, target_order, best_k)
    return cost, matching


# =============================================================================
# 固定反復バイナリサーチ版
# =============================================================================
#
# Delon et al. (2010) のバイナリサーチ方針を fixed-iteration にした版。
# 連続パラメータ θ ∈ [-0.5, 0.5] を固定回数だけ二分探索し、
# CDF統合によるW2^2コストを評価する。
#
# 実装方針:
#   - 収束判定は置かず、n_iters = ceil(log2(N)) + 8 回だけ更新する
#   - ループは lax.fori_loop のみ
#   - 分岐は jnp.where で表現し、lax.cond は使用しない
#
# コスト定義（CDF統合版）:
#   W2^2 = ∫_0^1 |F_u^{-1}(t) - F_v^{-1}(t)|^2 dt × (2π)^2
#   ここで F_u, F_v は [0,1) 正規化した角度の累積分布関数。


@jax.jit
def _compute_cost_shifted(
    source_sorted: jnp.ndarray,
    target_sorted: jnp.ndarray,
    theta: jnp.ndarray,
) -> jnp.ndarray:
    """シフトthetaでのW2^2コストを計算（バイナリサーチ版の内部関数）.

    SSW公式実装 (Bonet et al., sw_sphere.py Cost()) に準拠。

    アルゴリズム:
    1. 角度を[0, 1)に正規化
    2. ターゲットCDFをthetaだけシフト（円周の周期性を処理）
    3. 負のCDF値を循環シフトで後ろに移動
    4. ソースとターゲットのCDFを統合し、台形則の幅deltaを計算
    5. searchsorted + gather で区分定数ICDF（正しい分位関数）を構築
    6. コスト = sum(delta * (u_icdf - v_icdf)^2) * (2pi)^2
       floor(theta)による値オフセットで円を直線に展開済みのため、
       円周ラッピング min(|d|, 1-|d|) は不要

    Args:
        source_sorted: ソート済みソース角度 (N,)
        target_sorted: ソート済みターゲット角度 (N,)
        theta: シフトパラメータ ∈ [-0.5, 0.5]
    Returns:
        W2^2コスト (scalar)
    """
    n = source_sorted.shape[0]

    # [0, 2pi) -> [0, 1) に正規化
    source_values = source_sorted / (2 * jnp.pi)
    target_values = target_sorted / (2 * jnp.pi)

    # 等重みCDF: [1/n, 2/n, ..., 1]
    weights = jnp.ones(n) / n
    source_cdf = jnp.cumsum(weights)
    target_cdf = jnp.cumsum(weights)

    # --- ターゲットCDFをthetaだけシフト ---
    target_cdf_shifted = target_cdf - (theta - jnp.floor(theta))

    # 負のCDF値の処理（円周の周期性）
    mask_negative = target_cdf_shifted < 0

    # ターゲット値にfloor(theta)オフセット（負なら+1で次の周期へ）
    target_values_shifted = jnp.where(
        mask_negative,
        target_values + jnp.floor(theta) + 1,
        target_values + jnp.floor(theta),
    )

    # 負のCDF値を+1で[0,1]範囲に戻す
    target_cdf_shifted = jnp.where(
        mask_negative,
        target_cdf_shifted + 1,
        target_cdf_shifted,
    )

    # 負だった要素（+1済み）を後ろに循環シフトしてCDF昇順を復元
    n_negative = jnp.sum(mask_negative)
    target_cdf_shifted = jnp.roll(target_cdf_shifted, -n_negative)
    target_values_shifted = jnp.roll(target_values_shifted, -n_negative)

    # ターゲット値を拡張: 末尾に先頭+1を追加（周期境界）
    target_values_ext = jnp.concatenate(
        [target_values_shifted, target_values_shifted[:1] + 1]
    )

    # --- CDF統合: 台形則の幅delta ---
    cdf_sorted = jnp.sort(jnp.concatenate([source_cdf, target_cdf_shifted]))
    cdf_padded = jnp.concatenate([jnp.zeros(1), cdf_sorted])
    delta = cdf_padded[1:] - cdf_padded[:-1]

    # --- ソースICDF: searchsorted + gather（区分定数） ---
    # searchsortedはcdf_sorted[i]以上となる最初のsource_cdfインデックスを返す
    # → そのインデックスのsource_valuesが区分定数ICDFの値
    source_values_ext = jnp.concatenate([source_values, source_values[:1] + 1])
    u_index = jnp.searchsorted(source_cdf, cdf_sorted).clip(0, n - 1)
    source_icdf = source_values_ext[u_index]

    # --- ターゲットICDF: searchsorted + gather（区分定数） ---
    v_index = jnp.searchsorted(target_cdf_shifted, cdf_sorted).clip(0, n)
    target_icdf = target_values_ext[v_index]

    # --- コスト計算 ---
    # floor(theta)オフセットで円を直線に展開済み → 単純な二乗差
    # 正規化座標[0,1) → 角度[0,2pi) へのスケール変換: ×(2pi)^2
    cost = jnp.sum(delta * jnp.square(source_icdf - target_icdf)) * (2 * jnp.pi) ** 2

    return cost


@jax.jit
def _compute_cost_derivative(
    source_sorted: jnp.ndarray,
    target_sorted: jnp.ndarray,
    theta: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """数値微分でdC+, dC-を計算（バイナリサーチ版の内部関数）.

    Args:
        source_sorted: ソート済みソース角度 (N,)
        target_sorted: ソート済みターゲット角度 (N,)
        theta: シフトパラメータ
    Returns:
        (dC_plus, dC_minus): 右導関数と左導関数
    """
    eps = _EPS_DERIVATIVE
    cost_plus = _compute_cost_shifted(source_sorted, target_sorted, theta + eps)
    cost_minus = _compute_cost_shifted(source_sorted, target_sorted, theta - eps)
    cost_center = _compute_cost_shifted(source_sorted, target_sorted, theta)
    dC_plus = (cost_plus - cost_center) / eps
    dC_minus = (cost_center - cost_minus) / eps
    return dC_plus, dC_minus


def _fixed_binary_search_iterations(n: int) -> int:
    """固定反復回数 n_iters = ceil(log2(n)) + 8 を返す."""
    return int(math.ceil(math.log2(max(n, 1))) + 8)


@partial(jax.jit, static_argnames=("n_iters",))
def _circular_1d_ot_binary_search_fixed_iters(
    source_angles: jnp.ndarray,
    target_angles: jnp.ndarray,
    n_iters: int,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """円周上の1D OT（fixed-iteration binary-search版）.

    等重み前提。theta 区間 [-0.5, 0.5] を n_iters 回だけ二分探索する。
    反復回数は呼び出し側で固定され、while_loop / lax.cond は使用しない。

    CDF統合に基づくW2^2コストを返す。exact helper とは計算手法が異なるため、
    同一入力でもコスト値は微小に異なりうる（マッチングは同一）。

    Args:
        source_angles: ソース角度 (N,) ∈ [0, 2pi)
        target_angles: ターゲット角度 (N,) ∈ [0, 2pi)
        n_iters: 固定二分探索回数（static）

    Returns:
        (cost, matching):
            cost: W2^2コスト (scalar)
            matching: マッチングインデックス (N,) int32
                matching[i] = ソースi番目に対応するターゲットのインデックス
    """
    n = source_angles.shape[0]

    # ソート（インデックス保存）
    source_order = jnp.argsort(source_angles)
    target_order = jnp.argsort(target_angles)
    source_sorted = source_angles[source_order]
    target_sorted = target_angles[target_order]

    def loop_body(_i, state):
        theta_min, theta_max = state
        theta_mid = (theta_min + theta_max) / 2
        dC_plus, dC_minus = _compute_cost_derivative(
            source_sorted, target_sorted, theta_mid
        )
        del dC_minus

        move_right = dC_plus < 0
        new_theta_min = jnp.where(move_right, theta_mid, theta_min)
        new_theta_max = jnp.where(move_right, theta_max, theta_mid)
        return new_theta_min, new_theta_max

    final_theta_min, final_theta_max = lax.fori_loop(
        0,
        n_iters,
        loop_body,
        (
            jnp.array(-0.5, dtype=source_angles.dtype),
            jnp.array(0.5, dtype=source_angles.dtype),
        ),
    )
    final_theta = (final_theta_min + final_theta_max) / 2

    # 最終コスト
    cost = _compute_cost_shifted(source_sorted, target_sorted, final_theta)

    # マッチング復元
    # theta ∈ [-0.5, 0.5] は「ターゲットのソート済み配列を何要素分シフトするか」の正規化値
    shift_amount = jnp.round(final_theta * n).astype(jnp.int32)

    # source_rank[j] = 元のインデックスjのソート後位置
    source_rank = jnp.zeros(n, dtype=jnp.int32).at[source_order].set(jnp.arange(n))

    # matching[j] = target_order[(source_rank[j] + shift_amount) % n]
    target_pos = (source_rank + shift_amount) % n
    matching = target_order[target_pos]

    return cost, matching


def circular_1d_ot_binary_search(
    source_angles: jnp.ndarray,
    target_angles: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """円周上の1D OT（fixed-iteration binary-search版）.

    各呼び出しで n_iters = ceil(log2(N)) + 8 を一度だけ決め、
    fixed-iteration の二分探索で近似コストとマッチングを返す。
    理論計算量は O(n_iters × N log N)。
    """
    n_iters = _fixed_binary_search_iterations(source_angles.shape[0])
    return _circular_1d_ot_binary_search_fixed_iters(
        source_angles, target_angles, n_iters
    )


@partial(jax.jit, static_argnames=("n_iters", "refine_radius"))
def _circular_1d_ot_binary_refine_fixed_iters(
    source_angles: jnp.ndarray,
    target_angles: jnp.ndarray,
    n_iters: int,
    refine_radius: int,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Binary search で得た shift 近傍を直接 cyclic cost で再評価する."""
    if refine_radius < 0:
        raise ValueError("refine_radius must be non-negative")

    n = source_angles.shape[0]

    source_order = jnp.argsort(source_angles)
    target_order = jnp.argsort(target_angles)
    source_sorted = source_angles[source_order]
    target_sorted = target_angles[target_order]

    def loop_body(_i, state):
        theta_min, theta_max = state
        theta_mid = (theta_min + theta_max) / 2
        dC_plus, dC_minus = _compute_cost_derivative(
            source_sorted, target_sorted, theta_mid
        )
        del dC_minus

        move_right = dC_plus < 0
        new_theta_min = jnp.where(move_right, theta_mid, theta_min)
        new_theta_max = jnp.where(move_right, theta_max, theta_mid)
        return new_theta_min, new_theta_max

    final_theta_min, final_theta_max = lax.fori_loop(
        0,
        n_iters,
        loop_body,
        (
            jnp.array(-0.5, dtype=source_angles.dtype),
            jnp.array(0.5, dtype=source_angles.dtype),
        ),
    )
    final_theta = (final_theta_min + final_theta_max) / 2
    center_shift = jnp.round(final_theta * n).astype(jnp.int32)

    offsets = jnp.arange(-refine_radius, refine_radius + 1, dtype=jnp.int32)
    candidate_shifts = (center_shift + offsets) % n

    def cost_for_shift(k: jnp.ndarray) -> jnp.ndarray:
        target_shifted = jnp.roll(target_sorted, -k)
        dists = circular_distance(source_sorted, target_shifted)
        return jnp.mean(jnp.square(dists))

    candidate_costs = jax.vmap(cost_for_shift)(candidate_shifts)
    best_pos = jnp.argmin(candidate_costs)
    cost = candidate_costs[best_pos]
    best_k = candidate_shifts[best_pos]
    matching = _matching_from_sorted_shift(source_order, target_order, best_k)
    return cost, matching


def circular_1d_ot_binary_refine(
    source_angles: jnp.ndarray,
    target_angles: jnp.ndarray,
    refine_radius: int = 2,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """円周上の1D OT（binary-search + local exact refine版）.

    fixed-iteration binary search で推定した cyclic shift の周辺
    `2 * refine_radius + 1` 候補だけを、離散円周 W2^2 コストで直接評価する。
    完全な cyclic exact ではないが、binary search の丸め誤差を低コストで補正する。
    """
    n_iters = _fixed_binary_search_iterations(source_angles.shape[0])
    return _circular_1d_ot_binary_refine_fixed_iters(
        source_angles, target_angles, n_iters, refine_radius
    )


@partial(
    jax.jit,
    static_argnames=("coarse_shifts", "top_k", "refine_radius", "subsample_stride"),
)
def circular_1d_ot_coarse_refine(
    source_angles: jnp.ndarray,
    target_angles: jnp.ndarray,
    coarse_shifts: int = DEFAULT_COARSE_SHIFTS,
    top_k: int = DEFAULT_TOP_K,
    refine_radius: int = DEFAULT_REFINE_RADIUS,
    subsample_stride: int = DEFAULT_SUBSAMPLE_STRIDE,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """円周上の1D OT approximate hard matching（coarse-to-fine版）.

    ソート済み配列間の cyclic shift 候補を、まず `coarse_shifts` 個の
    粗い grid 上で評価する。粗評価では `subsample_stride` ごとに点を間引ける。
    その後、上位 `top_k` 個の shift の近傍 `±refine_radius` を全点で再評価し、
    最良 shift から hard matching を返す。

    Args:
        source_angles: ソース角度 (N,) ∈ [0, 2pi)
        target_angles: ターゲット角度 (N,) ∈ [0, 2pi)
        coarse_shifts: 粗探索で評価する shift 数（static）
        top_k: 粗探索の上位候補数（static）
        refine_radius: 各上位候補の局所探索半径（static）
        subsample_stride: 粗探索で使う rank 間引き幅（static）

    Returns:
        `(cost, matching)`。`matching[i]` は source 元インデックス `i` に
        対応する target 元インデックス。
    """
    if coarse_shifts <= 0:
        raise ValueError("coarse_shifts must be positive")
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    if refine_radius < 0:
        raise ValueError("refine_radius must be non-negative")
    if subsample_stride <= 0:
        raise ValueError("subsample_stride must be positive")

    n = source_angles.shape[0]
    coarse_count = min(coarse_shifts, n)
    effective_top_k = min(top_k, coarse_count)

    source_order = jnp.argsort(source_angles)
    target_order = jnp.argsort(target_angles)
    source_sorted = source_angles[source_order]
    target_sorted = target_angles[target_order]

    sample_positions = jnp.arange(0, n, subsample_stride, dtype=jnp.int32)
    coarse_shift_grid = (
        (jnp.arange(coarse_count, dtype=jnp.int32) * n) // coarse_count
    ).astype(jnp.int32)

    def approximate_cost_for_shift(k: jnp.ndarray) -> jnp.ndarray:
        target_positions = (sample_positions + k) % n
        dists = circular_distance(
            source_sorted[sample_positions],
            target_sorted[target_positions],
        )
        return jnp.mean(jnp.square(dists))

    coarse_costs = jax.vmap(approximate_cost_for_shift)(coarse_shift_grid)
    _, top_positions = lax.top_k(-coarse_costs, effective_top_k)
    top_shifts = coarse_shift_grid[top_positions]

    offsets = jnp.arange(-refine_radius, refine_radius + 1, dtype=jnp.int32)
    candidate_shifts = ((top_shifts[:, None] + offsets[None, :]) % n).reshape(-1)
    positions = jnp.arange(n, dtype=jnp.int32)

    def exact_cost_for_shift(k: jnp.ndarray) -> jnp.ndarray:
        target_positions = (positions + k) % n
        dists = circular_distance(source_sorted, target_sorted[target_positions])
        return jnp.mean(jnp.square(dists))

    candidate_costs = jax.vmap(exact_cost_for_shift)(candidate_shifts)
    best_pos = jnp.argmin(candidate_costs)
    cost = candidate_costs[best_pos]
    best_shift = candidate_shifts[best_pos]
    matching = _matching_from_sorted_shift(source_order, target_order, best_shift)
    return cost, matching


@jax.jit
def circular_w1_level_median_cost(
    source_angles: jnp.ndarray,
    target_angles: jnp.ndarray,
) -> jnp.ndarray:
    """円周 W1/CEMD cost-only baseline.

    等重み empirical measures について

        min_alpha ∫ |F_source(t) - F_target(t) - alpha| dt

    を level median で解く。戻り値は geodesic distance と同じラジアン単位の
    W1 cost であり、W2 matching は返さない。
    """
    n = source_angles.shape[0]
    mass = jnp.ones(n, dtype=source_angles.dtype) / n
    source = jnp.mod(source_angles, 2 * jnp.pi)
    target = jnp.mod(target_angles, 2 * jnp.pi)

    event_positions = jnp.concatenate([source, target])
    event_masses = jnp.concatenate([mass, -mass])
    order = jnp.argsort(event_positions)
    positions = event_positions[order]
    signed_masses = event_masses[order]

    levels = jnp.cumsum(signed_masses)
    next_positions = jnp.concatenate([positions[1:], positions[:1] + 2 * jnp.pi])
    widths = next_positions - positions

    level_order = jnp.argsort(levels)
    sorted_levels = levels[level_order]
    sorted_widths = widths[level_order]
    cumulative_widths = jnp.cumsum(sorted_widths)
    half_total_width = jnp.sum(widths) / 2
    median_idx = jnp.searchsorted(cumulative_widths, half_total_width, side="left")
    median_idx = jnp.clip(median_idx, 0, sorted_levels.shape[0] - 1)
    level_median = sorted_levels[median_idx]

    return jnp.sum(widths * jnp.abs(levels - level_median))


@jax.jit
def linear_circular_ot_uniform_cost(
    source_angles: jnp.ndarray,
    target_angles: jnp.ndarray,
) -> jnp.ndarray:
    """LCOT uniform-reference cost-only baseline.

    Martin et al. の uniform reference LCOT embedding

        \\hat nu(x) = F_nu^{-1}(x - E(nu) + 1/2) - x

    を等重み empirical measures に対して step-function 積分で評価する。
    戻り値は LCOT の二乗 cost であり、W2 matching は返さない。
    """
    n = source_angles.shape[0]
    source = jnp.sort(jnp.mod(source_angles / (2 * jnp.pi), 1.0))
    target = jnp.sort(jnp.mod(target_angles / (2 * jnp.pi), 1.0))

    alpha_source = jnp.mean(source) - 0.5
    alpha_target = jnp.mean(target) - 0.5
    grid = jnp.arange(n, dtype=source_angles.dtype) / n

    source_cuts = jnp.mod(grid + alpha_source, 1.0)
    target_cuts = jnp.mod(grid + alpha_target, 1.0)
    cuts = jnp.sort(jnp.concatenate([source_cuts, target_cuts]))
    next_cuts = jnp.concatenate([cuts[1:], cuts[:1] + 1.0])
    widths = next_cuts - cuts
    midpoints = jnp.mod(cuts + widths / 2, 1.0)

    source_q = jnp.mod(midpoints - alpha_source, 1.0)
    target_q = jnp.mod(midpoints - alpha_target, 1.0)
    source_idx = jnp.floor(source_q * n).astype(jnp.int32).clip(0, n - 1)
    target_idx = jnp.floor(target_q * n).astype(jnp.int32).clip(0, n - 1)

    diff = jnp.abs(source[source_idx] - target[target_idx])
    circular_diff = jnp.minimum(diff, 1.0 - diff)
    return jnp.sum(widths * jnp.square(2 * jnp.pi * circular_diff))


def circular_1d_ot(
    source_angles: jnp.ndarray,
    target_angles: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """円周上の1D OTデフォルト実装.

    スライス手法で使う標準 solver として、A100 benchmark で exact reference
    と一致しつつ `cyclic_vmap` より高速だった coarse-to-fine hard matching
    設定を返す。旧 fixed-iteration binary-search 版が必要な場合は
    `circular_1d_ot_binary_search` を、exact reference が必要な場合は
    `circular_1d_ot_cyclic_exact` または `circular_1d_ot_cyclic_chunked` を
    明示的に利用すること。
    """
    return circular_1d_ot_coarse_refine(source_angles, target_angles)
