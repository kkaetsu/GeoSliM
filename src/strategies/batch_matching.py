"""バッチマッチング関数モジュール

ミニバッチ単位でマッチング関数をvmapでバッチ化するためのユーティリティ。
静的引数をクロージャでキャプチャし、JIT再コンパイルを防止する。

パラメータ解釈テーブル（戦略カテゴリ別）:

| パラメータ        | Eigenvector系      | OT系             | 射影系        | STP系            |
|-------------------|--------------------|--------------------|---------------|-------------------|
| iter_budget       | 未使用             | Sinkhorn反復数     | 射影方向数L   | 未使用            |
| secondary_iters   | 衝突解消反復数     | 未使用             | 未使用        | 内部GDステップ数  |
| eps               | 未使用             | Sinkhorn正則化     | 未使用        | LapSum alpha      |
| tau_temperature   | 温度重み           | 未使用             | 未使用        | SoftSort tau      |

典型的な使用例:
    batched_fn = create_batched_matching_fn(
        matching_fn=compute_matrix_cat_eig_dist_matching,
        geom_dict=geom_dict,
        spectral_weights=spectral_weights,
        n_eigenfunctions=32,
        secondary_iters=1000,
    )
    # legacy hard matcher: (B, N, 3), (B, N, 3), (B, 2) -> (B, N)
    # pair sampler: (B, N, d), (B, N, d), (B, 2) -> (B, 2, N)
    batch_indices = batched_fn(source_batches, target_batches, batch_keys)
"""

from typing import Any, Callable, Dict, Optional

import jax
import jax.numpy as jnp

import core.interpolation as _interp_module
from core.interpolation import set_eigfn_evaluator


def validate_spectral_config(
    spectral_weights: Optional[jnp.ndarray],
    n_eigenfunctions: int,
) -> None:
    """スペクトル重みと固有関数数の整合性を検証する。

    Args:
        spectral_weights: スペクトル重み配列 (K,) または None
        n_eigenfunctions: 使用する固有関数数

    Raises:
        ValueError: spectral_weightsがNoneでなく、shape[0]がn_eigenfunctionsと不一致の場合
    """
    if spectral_weights is None:
        return

    if spectral_weights.shape[0] != n_eigenfunctions:
        raise ValueError(
            f"spectral_weights shape mismatch: "
            f"expected ({n_eigenfunctions},), got {spectral_weights.shape}. "
            f"spectral_weights.shape[0]={spectral_weights.shape[0]} != "
            f"n_eigenfunctions={n_eigenfunctions}"
        )


def _filter_geom_dict_for_jit(geom_dict: Dict[str, Any]) -> Dict[str, Any]:
    """geom_dictからJIT非互換の値（文字列等）を除去する。

    geom_dictにはmain.pyで注入されるPython文字列（manifold_type等）が
    含まれることがある。JITトレーサーは文字列をabstract arrayとして解釈
    できないため、クロージャにキャプチャする前にフィルタする必要がある。

    sphere/torusの固有関数評価はset_eigfn_evaluator()で事前バインドされた
    クロージャ（_interp_module._jit_eigfn_evaluator）経由で行うため、manifold_type文字列が
    geom_dict内になくても正しくdispatchされる。

    Returns:
        JIT互換のキーのみを含むgeom_dict（jnp.ndarray, int, float）
    """
    return {
        k: v for k, v in geom_dict.items()
        if isinstance(v, (jnp.ndarray, int, float))
    }


def create_batched_matching_fn(
    matching_fn: Callable[..., jnp.ndarray],
    geom_dict: Dict[str, Any],
    spectral_weights: Optional[jnp.ndarray],
    n_eigenfunctions: int,
    secondary_iters: int = 1000,
    weight_type: str = "biharmonic",
    iter_budget: int = 100,
    eps: float = 0.01,
    tau_temperature: float = 1.0,
) -> Callable[[jnp.ndarray, jnp.ndarray, jnp.ndarray], jnp.ndarray]:
    """バッチ化されたマッチング関数を生成する。

    静的引数（geom_dict, spectral_weights, n_eigenfunctionsなど）を
    クロージャでキャプチャし、JIT再コンパイルを防止する。
    vmap + JITでバッチ次元を効率的に処理する。

    Args:
        matching_fn: 単一バッチ用マッチング関数
            シグネチャ: (geom_dict, source, target, spectral_weights,
                        n_eigenfunctions, ..., key) -> indices
            legacy hard strategy: indices (N,)
            pair sampler strategy: pair indices (2, N)
        geom_dict: メッシュスペクトル幾何辞書（Pytree登録済み）
        spectral_weights: スペクトル重み (K,) または None
        n_eigenfunctions: 使用する固有関数数
        secondary_iters: 衝突解消の最大反復数（EST/MIN戦略用）
        weight_type: 重み種別（ot_spec_dist用）
            "biharmonic" | "diffusion" | "commutetime" | "linear" | "triharmonic"
        iter_budget: Sinkhorn最大反復数（ot_spec_dist用）
        eps: Sinkhornエントロピー正則化パラメータ（ot_spec_dist用）
        tau_temperature: 温度パラメータ（EST戦略の温度重み用）

    Returns:
        バッチ化されたマッチング関数
        シグネチャ: (source_batches, target_batches, batch_keys) -> indices
            - source_batches: (B, N, 3)
            - target_batches: (B, N, 3)
            - batch_keys: (B, 2) JAX PRNGキーのバッチ
            - indices: (B, N) マッチングインデックス、または pair sampler
              strategy では (B, 2, N) の source/target index pairs

    Note:
        - matching_fnは@jax.jitデコレートされている前提
        - geom_dictは全バッチで共有される（broadcast）
        - spectral_weightsも全バッチで共有される
        - batch_keysは各バッチで異なるキーを使用（確率的マッチング用）
    """
    if matching_fn.__name__ == "random_walk_matching":
        from rw_matching import make_matcher
        return make_matcher(iter_budget)

    # sphere/torus: 固有関数評価器の設定
    # trainer.pyのtrain_loopでJITフィルタ前に既に設定済みの場合はスキップ
    # （フィルタ済みgeom_dictにはmanifold_typeがないため再設定するとリセットされる）
    if _interp_module._jit_eigfn_evaluator is None:
        set_eigfn_evaluator(geom_dict)

    # 静的引数をクロージャでキャプチャ
    # geom_dictからJIT非互換の値（文字列等）を除去してキャプチャ
    _geom_dict = _filter_geom_dict_for_jit(geom_dict)
    _spectral_weights = spectral_weights
    _n_eigenfunctions = n_eigenfunctions
    _secondary_iters = secondary_iters
    _weight_type = weight_type
    _iter_budget = iter_budget
    _eps = eps
    _tau_temperature = tau_temperature

    def single_match(
        source: jnp.ndarray,
        target: jnp.ndarray,
        key: jax.Array,
    ) -> jnp.ndarray:
        """単一バッチのマッチング計算（クロージャでキャプチャ済みの引数を使用）

        Args:
            source: ソース点群 (N, 3)
            target: ターゲット点群 (N, 3)
            key: JAX PRNGキー

        Returns:
            マッチングインデックス (N,) または pair indices (2, N)
        """
        # 統一シグネチャで全引数を渡す
        # 不要な引数はmatching_fn側で無視する設計
        # dispatch.py の _identity_matching と同じシグネチャ順序
        return matching_fn(
            _geom_dict,
            source,
            target,
            _spectral_weights,
            _n_eigenfunctions,
            _secondary_iters,
            _weight_type,
            _iter_budget,
            _eps,
            _tau_temperature,
            key,
        )

    # vmap: バッチ次元（軸0）に沿ってマッピング
    # geom_dict, spectral_weightsはbroadcast（in_axesから除外）
    # source, target, keyは各バッチで異なる値を使用
    vmapped_match = jax.vmap(single_match, in_axes=(0, 0, 0))

    # JIT化してキャッシュ効率を向上
    return jax.jit(vmapped_match)


def create_batched_matching_fn_stateful(
    stateful_matching_fn: Callable[..., tuple],
    geom_dict: Dict[str, Any],
    spectral_weights: Optional[jnp.ndarray],
    n_eigenfunctions: int,
    secondary_iters: int = 1000,
    weight_type: str = "biharmonic",
    iter_budget: int = 100,
    eps: float = 0.01,
    tau_temperature: float = 1.0,
) -> Callable[[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray], tuple]:
    """STP戦略用: lax.scanでw_prevをcarryとして逐次処理するバッチマッチング関数を生成。

    vmapではなくlax.scanを使用するため、バッチは逐次処理される。
    w_prevがcarryとして各バッチ間で伝搬する（warm-start）。

    論文参照:
        - Min-STP Section 3.3 (3_method.tex L111-155): Mini-batch Training
          不完全推定量 J̄_{B,K}(f) = (1/K) Σ h_B(f; x_Sk, y_Tk) の理論的裏付け
        - Min-STP Section 3.1 Theorem 3.1 property 2 (3_method.tex L45-50):
          最適スライサーの転移可能性 → w_prev warm-start の理論的根拠
        - 補遺 Algorithm 1 (X_suppl.tex L1759-1792): ミニバッチ学習アルゴリズム

    設計判断:
        - vmap（バッチ並列）ではなく lax.scan（逐次 + carry）を使用する理由:
          vmap だと w_star が (n_batches, K) で返り、どの w_star を次バッチに
          渡すか未定義。lax.scan なら carry として自然に逐次伝搬できる。
        - geom_dict 等の静的引数はクロージャでキャプチャ（JIT再トレース防止）。
          w_prev のみが動的に変化する実行時引数。

    Args:
        stateful_matching_fn: stateful版マッチング関数
            シグネチャ: (..., w_prev) -> (indices, w_star)
        geom_dict: メッシュスペクトル幾何辞書
        spectral_weights: スペクトル重み (K,) または None
        n_eigenfunctions: 使用する固有関数数
        secondary_iters: inner optimization steps
        weight_type: 重み種別
        iter_budget: 未使用（統一シグネチャ）
        eps: LapSum alpha パラメータ
        tau_temperature: SoftSort tau パラメータ

    Returns:
        バッチ化されたstateful版マッチング関数
        シグネチャ: (source_batches, target_batches, batch_keys, w_prev) -> (all_indices, final_w)
            - source_batches: (B, N, 3)
            - target_batches: (B, N, 3)
            - batch_keys: (B, 2) JAX PRNGキーのバッチ
            - w_prev: (K,) 初期重みベクトル
            - all_indices: (B, N) マッチングインデックス
            - final_w: (K,) 最終重みベクトル
    """
    # sphere/torus: 固有関数評価器の設定（trainer.pyで既設定ならスキップ）
    if _interp_module._jit_eigfn_evaluator is None:
        set_eigfn_evaluator(geom_dict)

    # 静的引数をクロージャでキャプチャ
    # geom_dictからJIT非互換の値（文字列等）を除去してキャプチャ
    _geom_dict = _filter_geom_dict_for_jit(geom_dict)
    _spectral_weights = spectral_weights
    _n_eigenfunctions = n_eigenfunctions
    _secondary_iters = secondary_iters
    _weight_type = weight_type
    _iter_budget = iter_budget
    _eps = eps
    _tau_temperature = tau_temperature

    # === lax.scan carry 伝搬 (Min-STP transferability 応用) ===
    # carry = w_prev (K,): 前バッチで最適化された重みベクトル
    # output = indices (N,): マッチングインデックス
    #
    # 論文 Theorem 3.1 property 2 (3_method.tex L48-49):
    #   "for every f₁* ∈ argmin J_η(μ₁,ν₁;f), there exists f₂* ∈ argmin J_η(μ₂,ν₂;f)
    #    in the ε neighborhood of f₁*"
    # → ミニバッチ間で分布が類似しているため、前バッチの w_star が
    #   次バッチの良い初期値となる（transferability）。
    #
    # ALAEminstp.py では各バッチで独立に最適化（warm-start なし）。
    # 本実装では Theorem 3.1 の理論に基づき warm-start を導入。
    def scan_body(w_prev, batch):
        """lax.scan body: w_prevをcarryとしてstateful版マッチングを呼ぶ"""
        source, target, key = batch
        indices, w_star = stateful_matching_fn(
            _geom_dict, source, target, _spectral_weights,
            _n_eigenfunctions, _secondary_iters, _weight_type,
            _iter_budget, _eps, _tau_temperature, key,
            w_prev,
        )
        return w_star, indices  # carry=w_star, output=indices

    # === lax.scan によるバッチ逐次処理 ===
    # 通常の create_batched_matching_fn は vmap で並列処理するが、
    # STP stateful 版では w_prev carry が必要なため lax.scan で逐次処理。
    #
    # 入出力:
    #   init carry: w_prev (K,) — 通常 1/K uniform で初期化 (trainer.py)
    #   xs: (source_batches, target_batches, batch_keys) — 各 (B, ...)
    #   final carry: final_w (K,) — 最終バッチの w_star
    #   ys: all_indices (B, N) — 全バッチのマッチング結果
    #
    # パフォーマンス:
    #   逐次処理のためvmapより遅いが、STP inner GD が支配的なため
    #   バッチ間並列の影響は限定的。
    @jax.jit
    def batched_match(source_batches, target_batches, batch_keys, w_prev):
        """lax.scanによるstatefulバッチマッチング

        Args:
            source_batches: (B, N, 3)
            target_batches: (B, N, 3)
            batch_keys: (B, 2)
            w_prev: (K,) 初期carry

        Returns:
            (all_indices, final_w): ((B, N), (K,))
        """
        final_w, all_indices = jax.lax.scan(
            scan_body,
            w_prev,
            (source_batches, target_batches, batch_keys),
        )
        return all_indices, final_w

    return batched_match
