"""メッシュ Flow Matching の訓練ループ関数群

MeshTrainer クラスを分解し、JAX/JIT 互換の standalone 関数として再実装。
FMOGG 準拠のスペクトル補間、時間サンプリング、NLL/W2定期評価を提供。

ODE積分:
- Mesh / general geometry: Euler+projx（FMOGG Appendix H 準拠）
- Sphere / torus evaluation: adaptive dopri5（Chen & Lipman 2023 の
  hypersphere / high-dimensional flat torus 設定に整合）

時間サンプリング（FMOGG準拠）:
- Mesh (velocity_type="spectral"): (T,)時間グリッド → (T×N)展開
- 非Mesh (velocity_type="euclidean"): (N,)一様乱数

時間計測（JAXベストプラクティス）:
- JAXは非同期実行のため、block_until_ready()なしでは実際の計算時間を計測できない
- pytree対応: jax.tree_util.tree_map(lambda x: x.block_until_ready(), result)
- 参考: https://github.com/jax-ml/jax/blob/main/docs/benchmarking.md
"""

import logging
import math
import time
from functools import partial
from typing import Any, Callable, Dict, Optional, Tuple

import jax
import jax.numpy as jnp
import optax

from core.projection import projx, projx_local, proju
from core.geodesics import solve_path_batch
from evaluation.nll import _robust_nll_stats, compute_mesh_area, compute_nll
from evaluation.ode_solver import solve_ode
from evaluation.w2 import compute_geodesic_hungarian_w2
from strategies.batch_matching import create_batched_matching_fn
from training.cfm_loss import compute_rcfm_loss, compute_rcfm_loss_sphere, compute_rcfm_loss_torus
from core.manifolds.flat_torus import log_map as torus_log_map
from training.constants import (
    DEFAULT_TRAINING_ODE_STEPS,
    DEFAULT_EVAL_ODE_STEPS,
)

logger = logging.getLogger(__name__)


def _gather_hard_matched_targets(
    target_batches: jnp.ndarray,
    matched_indices: jnp.ndarray,
) -> jnp.ndarray:
    """Gather target batches for legacy hard matching indices."""
    return jax.vmap(lambda tgt, idx: tgt[idx], in_axes=(0, 0))(
        target_batches, matched_indices
    )


def _gather_pair_sampled_batches(
    source_batches: jnp.ndarray,
    target_batches: jnp.ndarray,
    pair_indices: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Gather source and target endpoints for pair-sampler strategies.

    Args:
        source_batches: Source batches with shape ``(B, N, d)``.
        target_batches: Target batches with shape ``(B, N, d)``.
        pair_indices: Integer indices with shape ``(B, 2, N)``.  The first row
            contains source indices and the second row contains target indices.
    """
    source_indices = pair_indices[:, 0, :]
    target_indices = pair_indices[:, 1, :]
    source_pair_batches = jax.vmap(lambda src, idx: src[idx], in_axes=(0, 0))(
        source_batches, source_indices
    )
    target_pair_batches = jax.vmap(lambda tgt, idx: tgt[idx], in_axes=(0, 0))(
        target_batches, target_indices
    )
    return source_pair_batches, target_pair_batches

# =============================================================================
# 設定・初期化ヘルパー
# =============================================================================

def _cfg_get(cfg_section: Optional[Any], field: str, default: Any) -> Any:
    """設定オブジェクトからフィールドを取得（デフォルト値付き）."""
    if cfg_section is None:
        return default
    return getattr(cfg_section, field, default)


def _sample_uniform_training_source(
    *,
    kind: str,
    n_samples: int,
    dim: int,
    key: jax.Array,
) -> jnp.ndarray:
    """Chen repo の `random_base` に対応する training-time base sampler."""
    if kind == "sphere_uniform":
        points = jax.random.normal(key, shape=(n_samples, dim))
        return points / jnp.maximum(jnp.linalg.norm(points, axis=-1, keepdims=True), 1e-12)
    if kind == "torus_uniform":
        return jax.random.uniform(
            key,
            shape=(n_samples, dim),
            minval=0.0,
            maxval=2.0 * jnp.pi,
        )
    raise ValueError(f"Unsupported fresh source sampler: {kind}")


def _should_evaluate(
    global_step: int,
    n_steps: int,
    steps_per_epoch: int,
    training_cfg: Any,
) -> bool:
    """ステップベース評価間隔の判定

    Args:
        global_step: 現在のグローバルステップ数
        n_steps: 総ステップ数
        steps_per_epoch: 1データパスあたりのステップ数
        training_cfg: 訓練設定

    Returns:
        このデータパスで評価を実行するかどうか
    """
    # 最終ステップの評価: skip_final_eval=Trueの場合はスキップ（速度測定用）
    skip_final_eval = _cfg_get(training_cfg, "skip_final_eval", False)
    if global_step >= n_steps:
        return not skip_final_eval
    # 初期状態は評価しない
    if global_step == 0:
        return False

    prev_step = global_step - steps_per_epoch

    eval_interval = _cfg_get(training_cfg, "eval_interval", 250)
    eval_dense_until = _cfg_get(training_cfg, "eval_dense_until", 0)
    eval_interval_dense = _cfg_get(training_cfg, "eval_interval_dense", 125)
    eval_interval_sparse = _cfg_get(training_cfg, "eval_interval_sparse", 1250)

    if eval_dense_until > 0:
        if global_step <= eval_dense_until:
            if eval_interval_dense <= 0:
                return False
            return (global_step // eval_interval_dense) > (prev_step // eval_interval_dense)
        else:
            if eval_interval_sparse <= 0:
                return False
            return (global_step // eval_interval_sparse) > (prev_step // eval_interval_sparse)

    return eval_interval > 0 and (global_step // eval_interval) > (prev_step // eval_interval)


def _create_optimizer(
    learning_rate: float,
    optimizer_name: str = "adamw",
    weight_decay: float = 0.0,
    grad_clip: Optional[float] = None,
    scheduler: str = "none",
    total_steps: Optional[int] = None,
    eps: float = 1e-8,
) -> optax.GradientTransformation:
    """Adam系オプティマイザ＋スケジューラ＋grad clip を構築する.

    Args:
        learning_rate: 初期学習率
        optimizer_name: "adamw" | "adam"
        weight_decay: L2正則化係数（adamwのみ）
        grad_clip: 勾配クリッピング閾値（None or 0.0で無効）
        scheduler: "none" | "cosine"
        total_steps: スケジューラのdecay_steps（cosine時に必須）
        eps: Adam epsilon（数値安定性）

    Returns:
        optax.GradientTransformation
    """
    # 学習率スケジューラの設定
    if scheduler == "cosine":
        if total_steps is None:
            raise ValueError("scheduler='cosine' requires total_steps")
        lr_schedule = optax.cosine_decay_schedule(
            init_value=learning_rate,
            decay_steps=total_steps,
            alpha=0.0,  # 最小学習率係数（PyTorchのeta_min=0に相当）
        )
    else:
        lr_schedule = learning_rate  # 固定学習率

    # オプティマイザの構築
    if optimizer_name == "adamw":
        base_opt = optax.adamw(lr_schedule, weight_decay=weight_decay, eps=eps)
    elif optimizer_name == "adam":
        base_opt = optax.adam(lr_schedule, eps=eps)
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")

    # 勾配クリッピング
    if grad_clip is not None and grad_clip > 0:
        return optax.chain(optax.clip_by_global_norm(grad_clip), base_opt)
    return base_opt


# =============================================================================
# データ処理ヘルパー
# =============================================================================

def _unpack_mesh_data(
    mesh_data: Any
) -> Tuple[
    jnp.ndarray, jnp.ndarray,
    Optional[jnp.ndarray], Optional[jnp.ndarray],
    Optional[jnp.ndarray], Optional[jnp.ndarray],
    Optional[jnp.ndarray], Optional[jnp.ndarray]
]:
    """mesh_dataからsource, target, val/test用データ, vertices, facesを展開.

    Args:
        mesh_data: メッシュデータ辞書

    Returns:
        (source, target, val_source, val_target, test_source, test_target, vertices, faces)
        - source, target: 訓練データ
        - val_source, val_target: 検証データ（評価用）
        - test_source, test_target: テストデータ（最終評価用、オプション）
        - vertices, faces: メッシュ頂点と面

    Raises:
        ValueError: mesh_dataがdictでない場合
    """
    if not isinstance(mesh_data, dict):
        raise ValueError("mesh_data には dict を渡してください。tuple形式は非推奨です。")

    source = mesh_data.get("source")
    target = mesh_data.get("target")
    val_source = mesh_data.get("val_source")
    val_target = mesh_data.get("val_target")
    test_source = mesh_data.get("test_source")
    test_target = mesh_data.get("test_target")
    vertices = mesh_data.get("vertices")
    faces = mesh_data.get("faces")
    return source, target, val_source, val_target, test_source, test_target, vertices, faces


# =============================================================================
# 速度場・ODE関連
# =============================================================================

def _make_velocity_field(
    model: Any, geometry: Optional[Dict[str, Any]]
) -> Callable[[Any, float, jnp.ndarray], jnp.ndarray]:
    """モデルから速度場関数を構築（FMOGGModel専用）.

    paramsを明示引数として受け取ることで、paramsが変わってもJIT再コンパイルが
    発生しない。velocity_fieldはstatic_argnamesに指定されるが、paramsは
    JAX PyTreeとして動的引数に渡される。

    FMOGGModelのUnbatchがbatched/unbatched両対応を担当。
    projuはバッチ専用のため、proju呼び出し時のみsqueeze処理を維持。

    Args:
        model: FMOGGModelインスタンス（Unbatch搭載必須）
        geometry: 幾何情報辞書（オプション）

    Note:
        - FMOGGModel（Unbatch搭載）専用。他のモデルを使用する場合は
          別途squeeze処理を実装する必要がある。
        - xはfloat型配列を想定。整数型は非対応。
        - Unbatchは入力が(D,)なら(D,)を、(N,D)なら(N,D)を返す契約。

    Raises:
        ValueError: xの次元が1または2以外の場合
    """

    def velocity_field(params: Any, t: float, x: jnp.ndarray, face_idx=None) -> jnp.ndarray:
        """速度場関数（face_idx提供時はprojx全面探索をスキップ）

        Args:
            params: モデルパラメータ（JAX PyTree、動的引数）
            t: 時刻スカラー
            x: 位置 (D,) or (N, D)
            face_idx: 面インデックス (1,) or (N,) - 提供時はprojxスキップ
        """
        # 形状チェック: 1D(単一点)または2D(バッチ)のみ対応
        if x.ndim not in (1, 2):
            raise ValueError(f"x must be 1D or 2D, got {x.ndim}D")

        # 入力形状を記録（proju用）
        squeeze = x.ndim == 1

        t = jnp.asarray(t)

        # モデル呼び出し: FMOGGModelのUnbatchが形状変換を担当
        # Unbatchはbatched(N,D)/unbatched(D,)両対応
        v_pred = model.apply(params, t=t, x=x)

        if geometry is not None:
            # projuはバッチ専用: 単一点の場合はバッチ化して呼び出し
            if squeeze:
                x_batched = x[None, :]
                v_batched = v_pred[None, :]
                fi = face_idx[None] if face_idx is not None else None
                v_proj = proju(geometry, x_batched, v_batched, face_idx=fi)[0]
            else:
                v_proj = proju(geometry, x, v_pred, face_idx=face_idx)
        else:
            v_proj = v_pred

        return v_proj

    return velocity_field


def _make_velocity_field_manifold(
    model: Any,
) -> Callable[[Any, float, jnp.ndarray], jnp.ndarray]:
    """非メッシュ多様体（sphere/torus）用の速度場関数を構築。

    メッシュ用と異なり、projuは不要（モデル内部でProjectToTangentが処理）。

    Args:
        model: FMOGGModelインスタンス

    Returns:
        velocity_field(params, t, x) -> v
    """

    def velocity_field(params: Any, t: float, x: jnp.ndarray, **kwargs) -> jnp.ndarray:
        t = jnp.asarray(t)
        return model.apply(params, t=t, x=x)

    return velocity_field


# =============================================================================
# 時間サンプリング（FMOGG準拠）
# =============================================================================

@partial(jax.jit, static_argnums=(1, 2))
def sample_time_mesh_fmogg(
    key: jax.Array,
    nsteps: int = 200,
    time_eps: float = 1e-5,
) -> jnp.ndarray:
    """FMOGG準拠のMesh時間サンプリング

    FMOGG model_pl.py:566-575準拠:
    - T+1分割でlinspaceを作成
    - 各時刻にノイズを追加（層化サンプリング）
    - 終端固定 (t[-1] = 1 - time_eps)
    - t=0を先頭に追加 → T+2長さ

    Args:
        key: JAX乱数キー
        nsteps: 時間ステップ数 (T)
        time_eps: 終端からの距離（数値安定性のため）

    Returns:
        t: (nsteps + 2,) 時刻配列 [0, t_1, t_2, ..., 1-time_eps]

    Note:
        JIT内ではPython例外は発生しないため、入力バリデーションは呼び出し側で行うこと。
    """
    t1 = 1.0 - time_eps
    T = nsteps

    # T+1分割のlinspace: [0, t1/(T), 2*t1/T, ..., t1]
    t_base = jnp.linspace(0, t1, T + 1)

    # 各区間にノイズを追加（層化サンプリング）
    noise = jax.random.uniform(key, (T + 1,)) * (t1 / T)
    t = t_base + noise

    # 終端を固定（ノイズで超えないように）
    t = t.at[-1].set(t1)

    # t=0を先頭に追加 → T+2長さ
    t = jnp.concatenate([jnp.array([0.0]), t])

    return t


def compute_sphere_training_targets(source, target, t):
    """S²上のCFM訓練ターゲットをjvpで計算（FMOGG準拠）。

    FMOGG (model_pl.py:602-612) と同様に、測地線path(t)のjvpで
    時刻依存のvelocity target u_tを計算する。

    cos/sin定式化: γ(s) = cos(s·θ)·x0 + sin(s·θ)·dir
    θとdirはsに依存しないため、jvpがcos/sinのみを微分し
    t=0でのnorm勾配NaN問題を回避。

    Args:
        source: S²上のソース点 (N, 3)
        target: S²上のターゲット点 (N, 3)
        t: 時刻 (N,)

    Returns:
        x_t: 測地線上の補間点 (N, 3)、projx済み
        u_t: x_tにおける速度ベクトル (N, 3)、T_{x_t}S²の元
    """
    from core.manifolds.sphere import log_map, projx as sphere_projx, proju as sphere_proju

    v = log_map(source, target)  # (N, 3), T_{source}S²
    theta = jnp.linalg.norm(v, axis=-1, keepdims=True)  # (N, 1)
    safe_theta = jnp.maximum(theta, 1e-15)
    direction = v / safe_theta  # (N, 3), 単位接ベクトル

    def path(s):
        # γ(s) = cos(s·θ)·source + sin(s·θ)·direction
        st = s[:, None] * theta  # (N, 1)
        return source * jnp.cos(st) + direction * jnp.sin(st)

    x_t, u_t = jax.jvp(path, (t,), (jnp.ones_like(t),))
    x_t = sphere_projx(x_t)
    u_t = sphere_proju(x_t, u_t)  # projx後のx_tに対して接空間射影
    return x_t, u_t


# =============================================================================
# 訓練ステップ・エポック関連
# =============================================================================

def create_train_step(
    model: Any,
    optimizer: optax.GradientTransformation,
    *,
    velocity_type: str = "euclidean",
    geometry: Optional[Dict[str, Any]] = None,
    mesh_nsteps: int = 200,
    mesh_time_eps: float = 1e-5,
) -> Callable[
    [Any, Any, jnp.ndarray, jnp.ndarray, jax.Array, Optional[Dict[str, Any]]], Tuple[Any, Any, jnp.ndarray]
]:
    """FMOGG準拠のJIT化済み train_step を構築する。

    FMOGG仕様:
    - Mesh (velocity_type="spectral"): (T,)時間グリッド → (T×N)展開で損失計算
    - Sphere (velocity_type="sphere"): simulation-free CFM、測地線補間
    - Torus (velocity_type="torus"): simulation-free CFM、周期的補間
    - 非Mesh (velocity_type="euclidean"): (N,)一様乱数で損失計算

    JIT最適化:
    - velocity_typeはstatic_argnamesで静的引数として扱われる
    - これによりJAXはvelocity_typeの値ごとに異なるコードパスをコンパイル
    - Python条件分岐はトレース時に解決され、実行時のオーバーヘッドなし

    Args:
        model: ニューラルネットワークモデル
        optimizer: Optaxオプティマイザ
        velocity_type: "euclidean" | "spectral" | "sphere" | "torus" | "graph"
        geometry: メッシュ幾何情報辞書
        mesh_nsteps: Mesh時の時間ステップ数 (FMOGG default: 200)
        mesh_time_eps: Mesh時の終端距離 (FMOGG default: 1e-5)

    Returns:
        JIT化されたtrain_step関数（velocity_typeは事前にバインド済み）
    """
    _optimizer = optimizer
    _mesh_nsteps = mesh_nsteps
    _mesh_time_eps = mesh_time_eps

    @partial(jax.jit, static_argnames=("velocity_type",))
    def _train_step_impl(
        params: Any,
        opt_state: Any,
        source: jnp.ndarray,
        target: jnp.ndarray,
        key: jax.Array,
        geometry_arg: Optional[Dict[str, Any]],
        *,
        velocity_type: str,
    ) -> Tuple[Any, Any, jnp.ndarray]:
        """JIT化された訓練ステップの内部実装.

        velocity_typeはstatic引数として扱われ、条件分岐はトレース時に解決される。
        """
        N = source.shape[0]
        key, t_key = jax.random.split(key)

        if velocity_type == "spectral" and geometry_arg is not None:
            # Mesh: FMOGG準拠の(T,)グリッド → (T×N)展開
            t = sample_time_mesh_fmogg(t_key, _mesh_nsteps, _mesh_time_eps)  # (T,)
            T = t.shape[0]

            # solve_path_batchで(T, N, 3)テンソル生成 + face_idx追跡
            x_t, v_target, face_idx_traj = solve_path_batch(
                geometry_arg, source, target, t
            )

            # (T×N, 3)にflatten
            x_t_flat = x_t.reshape(T * N, 3)
            v_target_flat = v_target.reshape(T * N, 3)
            t_flat = jnp.broadcast_to(t[:, None], (T, N)).reshape(-1)[:, None]
            # face_idx: (T, N) → (T*N,) クロージャキャプチャ（勾配対象外）
            face_idx_flat = face_idx_traj.reshape(T * N)

            def loss_fn(p):
                v_pred = model.apply(p, t=t_flat, x=x_t_flat)
                # face_idx_flatでprojx全面探索をスキップ
                v_pred = proju(geometry_arg, x_t_flat, v_pred, face_idx=face_idx_flat)
                return compute_rcfm_loss(v_pred, v_target_flat)

        elif velocity_type == "sphere":
            # S^2: FMOGG準拠のjvpベースvelocity target
            # u_t = d/dt[exp(x0, t * log(x0, x1))]: 時刻依存の測地線速度
            t = jax.random.uniform(t_key, (N,))
            x_t, u_t = compute_sphere_training_targets(source, target, t)
            dim = source.shape[-1]

            def loss_fn(p):
                v_pred = model.apply(p, t=t[:, None], x=x_t)
                return compute_rcfm_loss_sphere(v_pred, u_t, x_t, dim=dim)

        elif velocity_type == "torus":
            # T^d: simulation-free CFM
            # v_target = log_map(x0, x1): 最短経路方向の接ベクトル
            # x_t = (x0 + t * v_target) mod 2pi: 線形補間 + 周期化
            t = jax.random.uniform(t_key, (N,))
            v_target = torus_log_map(source, target)
            x_t = (source + t[:, None] * v_target) % (2 * jnp.pi)
            dim = source.shape[-1]

            def loss_fn(p):
                v_pred = model.apply(p, t=t[:, None], x=x_t)
                return compute_rcfm_loss_torus(v_pred, v_target, dim=dim)

        elif velocity_type == "graph":
            # Graph: Euclidean直線補間（projx不要、solve_path_batch不使用）
            # x_t = (1-t)*source + t*target, v_target = target - source
            t = jax.random.uniform(t_key, (N,))
            t_expanded = t[:, None]
            x_t = (1.0 - t_expanded) * source + t_expanded * target
            v_target = target - source

            def loss_fn(p):
                v_pred = model.apply(p, t=t_expanded, x=x_t)
                return compute_rcfm_loss(v_pred, v_target)

        else:
            # ユークリッド（非Mesh）: FMOGG準拠の一様乱数 t ~ U(0,1)
            t = jax.random.uniform(t_key, (N,))
            t_expanded = t[:, None]

            x_t = (1.0 - t_expanded) * source + t_expanded * target
            v_target = target - source

            def loss_fn(p):
                v_pred = model.apply(p, t=t_expanded, x=x_t)
                return compute_rcfm_loss(v_pred, v_target)

        loss, grads = jax.value_and_grad(loss_fn)(params)
        updates, new_opt_state = _optimizer.update(grads, opt_state, params)
        new_params = optax.apply_updates(params, updates)
        return new_params, new_opt_state, loss

    # velocity_typeをpartialでバインドし、呼び出し元のシグネチャを維持
    return partial(_train_step_impl, velocity_type=velocity_type)


def _create_scan_epoch(train_step_fn, ema_decay: float = 0.0):
    """scan-basedエポック関数を生成（JITキャッシュ対応）

    Args:
        train_step_fn: JIT化済みのtrain_step関数
        ema_decay: EMA減衰率（0.0の場合はEMA更新なし）

    Returns:
        scan_epoch関数（EMA更新付きまたはなし）
    """
    _ema_decay = ema_decay

    @jax.jit
    def scan_epoch(params, opt_state, src_batches, tgt_batches, rng, geometry, ema_params, ema_updates):
        """1エポックのバッチ処理をscanで実行

        Args:
            params: モデルパラメータ
            opt_state: オプティマイザ状態
            src_batches: ソースバッチ (n_batches, batch_size, dim)
            tgt_batches: ターゲットバッチ (n_batches, batch_size, dim)
            rng: 乱数キー
            geometry: 幾何情報
            ema_params: EMAパラメータ（Noneの場合はEMA更新なし）
            ema_updates: これまでのEMA更新回数

        Returns:
            (final_params, final_opt_state, mean_loss, final_ema_params, final_ema_updates)
        """
        def epoch_body(state, batch_data):
            current_params, current_opt_state, rng_key, current_ema, current_ema_updates = state
            source_batch, target_batch = batch_data
            rng_key, step_key = jax.random.split(rng_key)
            updated_params, updated_opt_state, loss = train_step_fn(
                current_params, current_opt_state,
                source_batch, target_batch, step_key, geometry
            )
            next_ema_updates = current_ema_updates + jnp.asarray(1, dtype=current_ema_updates.dtype)
            num_updates = next_ema_updates.astype(jnp.float32)
            warmup_decay = (1.0 + num_updates) / (10.0 + num_updates)
            effective_decay = jnp.minimum(jnp.asarray(_ema_decay, dtype=jnp.float32), warmup_decay)

            # EMA更新（ステップごと、Chen official repo準拠）
            # decay = min(decay, (1 + num_updates) / (10 + num_updates))
            # ema = decay * ema + (1 - decay) * params
            updated_ema = jax.lax.cond(
                _ema_decay > 0.0,
                lambda: optax.incremental_update(
                    new_tensors=updated_params,
                    old_tensors=current_ema,
                    step_size=1.0 - effective_decay,
                ),
                lambda: current_ema,
            )
            return (
                updated_params,
                updated_opt_state,
                rng_key,
                updated_ema,
                next_ema_updates,
            ), loss

        init_state = (params, opt_state, rng, ema_params, ema_updates)
        (final_params, final_opt_state, _, final_ema, final_ema_updates), losses = jax.lax.scan(
            epoch_body, init_state,
            (src_batches, tgt_batches),
        )
        return final_params, final_opt_state, jnp.mean(losses), final_ema, final_ema_updates

    return scan_epoch


def _run_epoch(
    params: Any,
    opt_state: Any,
    source: jnp.ndarray,
    target: jnp.ndarray,
    batch_size: int,
    batched_matching_fn: Callable,
    match_key: jax.Array,
    epoch_key: jax.Array,
    geometry: Optional[Dict[str, Any]],
    scan_epoch_fn: Callable,
    ema_params: Optional[Any] = None,
    ema_updates: Optional[jnp.ndarray] = None,
    # w_prev: STP stateful carry。Min-STP論文 Section 3.1 Theorem 3.1 property 2
    # (3_method.tex L45-50) の転移可能性に基づき、前エポックの w_star を warm-start として渡す。
    # Non-STP 戦略では None（stateless マッチング）。
    w_prev: Optional[jnp.ndarray] = None,
    max_batches: Optional[int] = None,
    fresh_source_kind: Optional[str] = None,
    fresh_target_kind: Optional[str] = None,
    wrapped_gaussian_centers: Optional[jnp.ndarray] = None,
    wrapped_gaussian_scale: float = 0.2,
    wrapped_gaussian_n_mixtures: int = 1,
    pair_sampler_strategy: bool = False,
) -> Tuple[
    Any,
    Any,
    jnp.ndarray,
    Optional[Any],
    jnp.ndarray,
    float,
    jnp.ndarray,
    Optional[jnp.ndarray],
]:
    """ミニバッチ単位でマッチング＋訓練を実行する。

    N=16000のような大規模データセットで(N×N)輸送行列を避けるため、
    マッチングはミニバッチ単位（batch_size×batch_size）で実行される。

    処理フロー:
        1. ソースとターゲットを独立にシャッフル
        2. 循環パディング → バッチ分割
        3. 各バッチでマッチング計算（Python loop、scan外）
        4. scan_epoch_fnで訓練

    Args:
        params: モデルパラメータ
        opt_state: オプティマイザ状態
        source: ソースサンプル (N, D)
        target: ターゲットサンプル (N, D)
        batch_size: バッチサイズ
        batched_matching_fn: 事前構築済みのバッチマッチング関数
            train_loopで1回だけ生成し、全エポックで再利用する。
            毎エポック生成するとJIT再トレースが発生しGPU使用率が低下する。
        match_key: マッチング用乱数キー
        epoch_key: エポック用乱数キー
        geometry: 幾何情報
        scan_epoch_fn: scan-basedエポック関数
        ema_params: EMAパラメータ（Noneの場合はEMA更新なし）
        ema_updates: これまでのEMA更新回数
        w_prev: STP stateful carry (optional). (K,) weight vector for warm-start.
            None for non-stateful strategies.
        max_batches: この呼び出しで実行する最大 batch 数。`n_steps` を
            PyTorch Lightning `max_steps` と同じ optimizer update 数として
            厳密に止めるため、最終 data pass で使う。
        fresh_source_kind: Chen repo の `random_base` に合わせ、固定 source
            配列ではなく fresh source をサンプルする場合の sampler 名。
        fresh_target_kind: wrapped torus のように target も stream として
            再サンプルする場合の sampler 名。
        pair_sampler_strategy: True の場合、batched_matching_fn は
            ``(n_batches, 2, batch_size)`` の source/target pair indices を返す。
            False の場合は従来通り target index のみを返す。

    Returns:
        (new_params, new_opt_state, mean_loss, new_ema_params, new_ema_updates,
         match_elapsed, matched_indices, w_prev)
        match_elapsed: マッチング計算の所要時間（秒）
        matched_indices: 従来戦略では (n_batches, batch_size) の target indices。
            pair sampler 戦略では (n_batches, 2, batch_size) の source/target pair indices。
        w_prev: 更新されたw_prev (stateful戦略のみ、それ以外はNone)
    """
    if ema_updates is None:
        ema_updates = jnp.asarray(0, dtype=jnp.int32)

    n_samples = target.shape[0]
    n_batches_full = (n_samples + batch_size - 1) // batch_size
    n_batches = n_batches_full if max_batches is None else min(n_batches_full, int(max_batches))
    if n_batches <= 0:
        raise ValueError(f"n_batches must be positive, got {n_batches}")
    padded_size = n_batches * batch_size

    # ソースとターゲットを独立にシャッフル
    # ミニバッチOT近似: 各ターゲットは同一バッチ内のソースとのみマッチ
    key, shuffle_key1, shuffle_key2, fresh_source_key, fresh_target_key = jax.random.split(match_key, 5)

    def _shuffle_and_pad(values: jnp.ndarray, shuffle_key: jax.Array) -> jnp.ndarray:
        values_n = values.shape[0]
        perm = jax.random.permutation(shuffle_key, values_n)
        shuffled = values[perm]
        if padded_size <= values_n:
            return shuffled[:padded_size]
        n_repeats = (padded_size + values_n - 1) // values_n
        return jnp.tile(shuffled, (n_repeats, 1))[:padded_size]

    source_padded = None
    if fresh_target_kind == "wrapped_gaussian":
        if wrapped_gaussian_centers is None:
            raise ValueError("fresh wrapped_torus target sampling requires wrapped_gaussian_centers")
        from datasets.torus_datasets import sample_wrapped_gaussian_pair

        samples = sample_wrapped_gaussian_pair(
            dim=int(target.shape[-1]),
            n_samples=padded_size,
            scale=float(wrapped_gaussian_scale),
            n_mixtures=int(wrapped_gaussian_n_mixtures),
            key=fresh_target_key,
            centers=wrapped_gaussian_centers,
        )
        target_padded = jnp.asarray(samples["target"])
        if fresh_source_kind == "torus_uniform":
            source_padded = jnp.asarray(samples["source"])
    elif fresh_target_kind is None:
        target_padded = _shuffle_and_pad(target, shuffle_key2)
    else:
        raise ValueError(f"Unsupported fresh target sampler: {fresh_target_kind}")

    if source_padded is None:
        if fresh_source_kind is None:
            source_padded = _shuffle_and_pad(source, shuffle_key1)
        else:
            source_padded = _sample_uniform_training_source(
                kind=fresh_source_kind,
                n_samples=padded_size,
                dim=int(source.shape[-1]),
                key=fresh_source_key,
            )

    # バッチに分割
    source_batches = source_padded.reshape(n_batches, batch_size, -1)
    target_batches = target_padded.reshape(n_batches, batch_size, -1)

    # バッチキーを事前分割し、vmapで一括マッチング（時間計測付き）
    batch_keys = jax.random.split(key, n_batches)
    match_start = time.perf_counter()
    # === STP stateful vs 通常 stateless マッチング分岐 ===
    # w_prev is not None → STP戦略: lax.scan carry で w_prev を伝搬
    #   batched_matching_fn は create_batched_matching_fn_stateful で生成
    #   (batch_matching.py L145-224)
    #   返り値: (matched_indices, w_prev_updated)
    # w_prev is None → 通常戦略: vmap で並列マッチング
    #   batched_matching_fn は create_batched_matching_fn で生成
    #   返り値: matched_indices のみ
    if w_prev is not None:
        matched_indices, w_prev = batched_matching_fn(
            source_batches, target_batches, batch_keys, w_prev
        )
        jax.block_until_ready(matched_indices)
        jax.block_until_ready(w_prev)
    else:
        matched_indices = batched_matching_fn(source_batches, target_batches, batch_keys)
        jax.block_until_ready(matched_indices)
    match_elapsed = time.perf_counter() - match_start

    # マッチング結果を訓練用 endpoint batches に変換する。
    # legacy hard strategy: source はそのまま、target だけを target indices で gather。
    # pair sampler strategy: soft plan から sampled された source/target pairs の両方を gather。
    if pair_sampler_strategy:
        source_train_batches, target_train_batches = _gather_pair_sampled_batches(
            source_batches, target_batches, matched_indices
        )
    else:
        source_train_batches = source_batches
        target_train_batches = _gather_hard_matched_targets(
            target_batches, matched_indices
        )

    # 既存のscan_epoch_fnで訓練（EMA更新含む）
    new_params, new_opt_state, mean_loss, new_ema_params, new_ema_updates = scan_epoch_fn(
        params, opt_state,
        source_train_batches, target_train_batches,
        epoch_key, geometry,
        ema_params, ema_updates,
    )
    return (
        new_params,
        new_opt_state,
        mean_loss,
        new_ema_params,
        new_ema_updates,
        match_elapsed,
        matched_indices,
        w_prev,
    )


# =============================================================================
# 評価関連
# =============================================================================

def _generate_samples_ode(
    velocity_field: Callable,
    params: Any,
    source: jnp.ndarray,
    geom_dict: Dict[str, Any],
    num_steps: int = DEFAULT_EVAL_ODE_STEPS,
) -> jnp.ndarray:
    """Forward Euler ODE + projx によるサンプル生成（FMOGG準拠）

    FMOGG model_pl.py L412-422:
    projx_integrator_return_last with Euler + projx every step.
    t = linspace(0, 1, num_steps + 1), default 1000 steps.

    Args:
        velocity_field: 速度場関数 (params, t, x) -> v
        params: モデルパラメータ（JAX PyTree）
        source: ソースサンプル (N, 3)
        geom_dict: メッシュ幾何情報辞書
        num_steps: Eulerステップ数（FMOGG論文: 評価時1000）

    Returns:
        生成サンプル (N, 3)
    """
    ts = jnp.linspace(0.0, 1.0, num_steps + 1)
    face_neighbors = geom_dict['face_neighbors']

    # 初回: 全面探索でface_idxを取得
    init_proj = projx(geom_dict, source)
    init_face_idx = init_proj['face_idx']  # (N,)

    def euler_step(carry, t_idx):
        x, face_idx = carry
        t0 = ts[t_idx]
        dt = ts[t_idx + 1] - t0
        # face_idxでprojx全面探索をスキップ
        v = velocity_field(params, t0, x, face_idx=face_idx)
        x_new = x + dt * v
        # 局所探索: 前ステップのface_idxの隣接面のみ探索
        proj_result = projx_local(geom_dict, x_new, face_idx, face_neighbors)
        return (proj_result['projected_points'], proj_result['face_idx']), None

    (x_final, _), _ = jax.lax.scan(
        euler_step, (source, init_face_idx), jnp.arange(num_steps)
    )
    return x_final


def evaluate_metrics(
    velocity_field: Callable,
    params: Any,
    geometry: Optional[Dict[str, Any]],
    source: jnp.ndarray,
    target: jnp.ndarray,
    mesh_area: jnp.ndarray,
    eval_div_mode: str,
    eval_num_steps: int,
    eval_key: jax.Array,
    precision_mode: str = "standard",
    compute_nll_metric: bool = True,
) -> Dict[str, float]:
    """NLLとW2距離を計算して辞書で返す.

    公開API: 訓練中評価および外部からの評価呼び出しに使用する。
    W2距離は測地線距離 + Hungarian法（厳密W2）で計算する。
    geodesic_matrixがgeom_dict内に必須。

    Args:
        velocity_field: 速度場関数 (params, t, x) -> v
        params: モデルパラメータ（JAX PyTree）
        geometry: 幾何情報辞書（geom_dict、geodesic_matrix必須）
        source: ソースサンプル (N, 3)
        target: ターゲットサンプル (N, 3)
        mesh_area: メッシュ総面積
        eval_div_mode: ダイバージェンス計算モード ("exact" | "rademacher")
        eval_num_steps: ODEステップ数
        eval_key: 乱数キー
        precision_mode: 未使用（後方互換性のため残存）

    Returns:
        {"nll_mean": float, "w2_distance": float}
    """
    if geometry is None:
        raise ValueError(
            "geometry is required for W2 evaluation. "
            "Pass geom_dict with geodesic_matrix."
        )
    if "geodesic_matrix" not in geometry:
        raise ValueError(
            "geodesic_matrix is required in geom_dict for W2 evaluation. "
            "Compute it with compute_geodesic_matrix_cached and store in geom_dict."
        )

    # サンプル生成（Euler+projx、FMOGG準拠）
    generated = _generate_samples_ode(velocity_field, params, source, geometry, num_steps=eval_num_steps)

    # 測地線距離 + Hungarian法による厳密W2距離
    w2_distance = compute_geodesic_hungarian_w2(
        generated, target, geometry["geodesic_matrix"], geometry,
    )

    if not compute_nll_metric:
        return {
            "nll_mean": float("nan"),
            "nll_std": float("nan"),
            "nll_n_samples": 0,
            "nll_failed": False,
            "nll_error": None,
            "nll_skipped": True,
            "w2_distance": float(w2_distance),
        }

    # NLL計算（FMOGG準拠: use_projx=True）
    nll_values = compute_nll(
        velocity_field, target, mesh_area, geom_dict=geometry,
        params=params,
        div_mode=eval_div_mode, num_steps=eval_num_steps, use_projx=True, key=eval_key,
    )

    nll_mean = jnp.mean(nll_values)

    return {
        "nll_mean": float(nll_mean),
        "nll_std": float(jnp.std(nll_values)),
        "nll_n_samples": int(len(target)),
        "nll_failed": False,
        "nll_error": None,
        "nll_skipped": False,
        "w2_distance": float(w2_distance),
    }


def _generate_samples_ode_manifold(
    velocity_field: Callable,
    params: Any,
    source: jnp.ndarray,
    manifold_type: str,
    num_steps: int = DEFAULT_EVAL_ODE_STEPS,
) -> jnp.ndarray:
    """sphere/torus用のsimple-manifold sampling ODE.

    Chen & Lipman 2023 evaluate simple manifolds (hypersphere / high-dimensional
    flat torus) with adaptive `dopri5`, while per-step projection is reserved
    for mesh geometries. The reference repo implements the same split through
    the `eval_projx=False` branch in `manifm/model_pl.py`.

    We therefore integrate the ambient/simple-manifold ODE adaptively here and
    only project once at the end to recover canonical manifold coordinates.

    Args:
        velocity_field: 速度場関数 (params, t, x) -> v
        params: モデルパラメータ（JAX PyTree）
        source: ソースサンプル (N, D)
        manifold_type: "sphere" | "torus"
        num_steps: 初期ステップ幅ヒント用の分割数

    Returns:
        生成サンプル (N, D)
    """
    from core.manifolds.sphere import projx as sphere_projx
    from core.manifolds.flat_torus import projx as torus_projx

    if manifold_type == "sphere":
        m_projx = sphere_projx
        atol = rtol = 1e-7  # Chen & Lipman 2023, hypersphere evaluation
    else:
        m_projx = torus_projx
        atol = rtol = 1e-5  # Chen & Lipman 2023, high-dimensional flat torus

    dt0 = 1.0 / max(1, num_steps)
    x_final_raw = solve_ode(
        lambda t, x, params_arg: velocity_field(params_arg, t, x),
        source,
        args=params,
        t0=0.0,
        t1=1.0,
        dt0=dt0,
        solver_type="dopri5",
        rtol=rtol,
        atol=atol,
    )
    return m_projx(x_final_raw)


def evaluate_metrics_manifold(
    velocity_field: Callable,
    params: Any,
    geom_dict: Dict[str, Any],
    source: jnp.ndarray,
    target: jnp.ndarray,
    manifold_type: str,
    div_mode: str = "exact",
    num_steps: int = 1000,
    key: Optional[jax.Array] = None,
    compute_nll_metric: bool = True,
    compute_w2_metric: bool = True,
    w2_max_samples: Optional[int] = None,
    eval_batch_size: Optional[int] = None,
) -> Dict[str, float]:
    """非メッシュ多様体のNLL/W2評価。

    メッシュのevaluate_metricsとは分離: geodesic_matrix不要、projx不要。

    Args:
        velocity_field: 速度場関数 (params, t, x) -> v
        params: モデルパラメータ
        geom_dict: 幾何情報辞書
        source: ソースサンプル (N, D)
        target: ターゲットサンプル (N, D)
        manifold_type: "sphere" | "torus"
        div_mode: ダイバージェンス計算モード
        num_steps: ODEステップ数
        key: 乱数キー

    Returns:
        {"nll_mean": float, "w2_distance": float, ...}
    """
    if key is None:
        key = jax.random.PRNGKey(0)

    generated = None
    if compute_w2_metric:
        generated = _generate_samples_ode_manifold(
            velocity_field, params, source, manifold_type, num_steps,
        )

    if manifold_type == "sphere":
        source_distribution = geom_dict.get("source_distribution", "uniform")
        source_kappa = (
            float(geom_dict["source_kappa"])
            if "source_kappa" in geom_dict and geom_dict["source_kappa"] is not None
            else None
        )
        if compute_w2_metric:
            from evaluation.w2 import compute_w2_sphere

            w2 = compute_w2_sphere(generated, target, max_samples=w2_max_samples)
        else:
            w2 = float("nan")
        if compute_nll_metric and source_distribution == "empirical":
            logger.warning(
                "Skipping sphere NLL because source_distribution='empirical' has no "
                "analytic base density."
            )
            nll_result = {
                "nll_mean": float("nan"),
                "nll_std": float("nan"),
                "nll_all": None,
                "integ_error": float("nan"),
                "nll_failed": False,
                "nll_error": "NLL is undefined for empirical sphere source distributions",
                "nll_skipped": True,
            }
            nll_target = target[:0]
        elif compute_nll_metric:
            from evaluation.nll import compute_nll_sphere_fmogg

            # Cap NLL evaluation samples for high-dimensional manifolds to avoid
            # Jacobian OOM with div_mode=exact. W2 can be independently capped.
            dim = target.shape[-1]
            max_jacobian_bytes = 800_000_000
            nll_max_samples = max(50, int(max_jacobian_bytes / (dim * dim * 4)))
            nll_target = target[:min(len(target), nll_max_samples)]
            nll_result = _compute_nll_with_optional_batches(
                lambda batch, batch_key: compute_nll_sphere_fmogg(
                    velocity_field,
                    params,
                    batch,
                    batch_key,
                    num_steps,
                    div_mode,
                    source_distribution=source_distribution,
                    source_kappa=source_kappa,
                    source_centers=geom_dict.get("source_centers"),
                ),
                nll_target,
                key,
                eval_batch_size,
            )
        else:
            nll_result = {
                "nll_mean": float("nan"),
                "nll_std": float("nan"),
                "nll_all": None,
                "integ_error": float("nan"),
                "nll_failed": False,
                "nll_error": None,
                "nll_skipped": True,
            }
            nll_target = target[:0]
    elif manifold_type == "torus":
        dim_torus = geom_dict.get("dim", 2)
        source_distribution = geom_dict.get("source_distribution", "uniform")
        source_kappa = (
            float(geom_dict["source_kappa"])
            if "source_kappa" in geom_dict and geom_dict["source_kappa"] is not None
            else None
        )
        source_noise_scale = (
            float(geom_dict["source_noise_scale"])
            if "source_noise_scale" in geom_dict and geom_dict["source_noise_scale"] is not None
            else None
        )
        if compute_w2_metric:
            from evaluation.w2 import compute_w2_torus

            w2 = compute_w2_torus(generated, target, max_samples=w2_max_samples)
        else:
            w2 = float("nan")
        if compute_nll_metric:
            from evaluation.nll import compute_nll_torus

            dim = target.shape[-1]
            max_jacobian_bytes = 800_000_000
            nll_max_samples = max(50, int(max_jacobian_bytes / (dim * dim * 4)))
            nll_target = target[:min(len(target), nll_max_samples)]
            nll_result = _compute_nll_with_optional_batches(
                lambda batch, batch_key: compute_nll_torus(
                    velocity_field,
                    params,
                    batch,
                    batch_key,
                    dim_torus,
                    num_steps,
                    div_mode,
                    source_distribution=source_distribution,
                    source_kappa=source_kappa,
                    source_centers=geom_dict.get("source_centers"),
                    source_factor_loadings=geom_dict.get("source_factor_loadings"),
                    source_noise_scale=source_noise_scale,
                ),
                nll_target,
                key,
                eval_batch_size,
            )
        else:
            nll_result = {
                "nll_mean": float("nan"),
                "nll_std": float("nan"),
                "nll_all": None,
                "integ_error": float("nan"),
                "nll_failed": False,
                "nll_error": None,
                "nll_skipped": True,
            }
            nll_target = target[:0]
    else:
        raise ValueError(f"evaluate_metrics_manifold does not support: {manifold_type}")

    return {
        "nll_mean": nll_result["nll_mean"],
        "nll_n_samples": len(nll_target),
        "w2_distance": w2,
        "nll_skipped": nll_result.get("nll_skipped", not compute_nll_metric),
        **{
            k: v
            for k, v in nll_result.items()
            if k not in ("nll_mean", "w2_distance", "nll_skipped")
        },
    }


def _compute_nll_with_optional_batches(
    compute_fn: Callable[[jnp.ndarray, jax.Array], Dict[str, Any]],
    samples: jnp.ndarray,
    key: jax.Array,
    eval_batch_size: Optional[int],
) -> Dict[str, Any]:
    """NLL 評価を必要に応じて mini-batch に分割する。

    Chen repo の validation/test は DataLoader の `val_batch_size` 単位で
    `compute_exact_loglikelihood` を呼ぶため、wrapped torus の 20000 点評価を
    一括 JAX ODE solve しないよう同じ形に揃える。
    """
    n_samples = int(samples.shape[0])
    if eval_batch_size is None or int(eval_batch_size) <= 0 or n_samples <= int(eval_batch_size):
        return compute_fn(samples, key)

    batch_size = int(eval_batch_size)
    nll_chunks = []
    integ_errors = []
    errors = []
    failed = False

    for batch_idx, start in enumerate(range(0, n_samples, batch_size)):
        batch = samples[start:start + batch_size]
        batch_key = jax.random.fold_in(key, batch_idx)
        result = compute_fn(batch, batch_key)
        nll_all = result.get("nll_all")
        if nll_all is None:
            nll_all = jnp.full((batch.shape[0],), result.get("nll_mean", jnp.nan), dtype=batch.dtype)
        nll_chunks.append(jnp.asarray(nll_all))
        integ_error = result.get("integ_error")
        if integ_error is not None:
            integ_errors.append(float(integ_error))
        if result.get("nll_failed", False):
            failed = True
        if result.get("nll_error"):
            errors.append(str(result["nll_error"]))

    nll_all = jnp.concatenate(nll_chunks, axis=0)
    return {
        "nll_mean": float(jnp.mean(nll_all)),
        "nll_std": float(jnp.std(nll_all)),
        "nll_all": nll_all,
        **_robust_nll_stats(nll_all),
        "integ_error": max(integ_errors) if integ_errors else float("nan"),
        "nll_failed": failed,
        "nll_error": "; ".join(errors) if errors else None,
    }


def _select_validation_eval_pair(
    cfg: Any,
    mesh_data: Dict[str, Any],
    fallback_source: jnp.ndarray,
    fallback_target: jnp.ndarray,
    key: jax.Array,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """validation 評価用 pair を返す。

    Official Chen repo の `Wrapped` dataset は index を無視して毎回 fresh
    sample を返すため、wrapped torus だけは validation 評価時にも固定
    validation split ではなく同じ mixture centers から再サンプルする。
    """
    dataset_cfg = getattr(cfg, "dataset", None)
    evaluation_cfg = getattr(cfg, "evaluation", None)
    dataset_name = str(_cfg_get(dataset_cfg, "name", ""))
    fresh_val_samples = int(_cfg_get(evaluation_cfg, "fresh_val_samples", 0) or 0)

    if not dataset_name.startswith("wrapped_torus") or fresh_val_samples <= 0:
        return fallback_source, fallback_target

    centers = mesh_data.get("wrapped_gaussian_centers")
    if centers is None:
        raise ValueError(
            "wrapped_torus fresh validation resampling requires "
            "'wrapped_gaussian_centers' in mesh_data"
        )

    from datasets.torus_datasets import sample_wrapped_gaussian_pair

    samples = sample_wrapped_gaussian_pair(
        dim=int(_cfg_get(dataset_cfg, "dim", fallback_target.shape[-1])),
        n_samples=fresh_val_samples,
        scale=float(_cfg_get(dataset_cfg, "scale", 0.2)),
        n_mixtures=int(_cfg_get(dataset_cfg, "n_mixtures", 1)),
        key=key,
        centers=centers,
    )
    return jnp.asarray(samples["source"]), jnp.asarray(samples["target"])


# =============================================================================
# 訓練ループ（メインエントリポイント）
# =============================================================================

def train_loop(
    cfg: Any,
    model: Any,
    params: Any,
    geom_dict: Dict[str, Any],
    spectral_weights: Optional[jnp.ndarray],
    matching_fn: Callable[..., jnp.ndarray],
    mesh_data: Any,
    key: jax.Array,
    compile_time: Optional[float] = None,
    time_limit_seconds: Optional[float] = None,
) -> Tuple[Any, Any, Dict[str, Any]]:
    """訓練ループのエントリポイント.

    Args:
        cfg: Hydra設定オブジェクト
        model: ニューラルネットワークモデル
        params: モデルパラメータ
        geom_dict: 幾何情報辞書
        spectral_weights: スペクトル重み
        matching_fn: マッチング関数
        mesh_data: メッシュデータ
        key: JAX乱数キー
        compile_time: main.pyで計測した準備時間（データロード + モデル初期化 + JITコンパイル）
        time_limit_seconds: 訓練時間の上限（秒）。Noneで無制限。
            compile_timeとeval_timeは含まない（純粋な訓練時間のみカウント）。

    Returns:
        (params, opt_state, metrics) - metricsにはtime_recordsを含む

    時間計測（JAXベストプラクティス）:
        - compile_time: main.pyで計測（データ読込 + モデル初期化 + 初回JITコンパイル）
        - train_times: 各エポックの純粋な訓練時間（block_until_ready後に計測）
        - eval_times: 評価処理の時間（NLL + W2計算、エポック番号がキー）
    """
    training_cfg = getattr(cfg, "training", None)
    strategy_cfg = getattr(cfg, "strategy", None)
    evaluation_cfg = getattr(cfg, "evaluation", None)

    dataset_cfg = getattr(cfg, "dataset", None)
    manifold_type = _cfg_get(dataset_cfg, "manifold_type", "mesh")

    batch_size = _cfg_get(training_cfg, "batch_size", 64)
    learning_rate = _cfg_get(training_cfg, "learning_rate", 1e-3)
    optimizer_name = _cfg_get(training_cfg, "optimizer", "adamw")
    weight_decay = _cfg_get(training_cfg, "weight_decay", 0.0)
    grad_clip = _cfg_get(training_cfg, "grad_clip", 10.0)
    # FMOGG準拠: Mesh時間サンプリング設定（論文 Appendix H: 300ステップ）
    mesh_nsteps = _cfg_get(training_cfg, "mesh_nsteps", DEFAULT_TRAINING_ODE_STEPS)
    mesh_time_eps = _cfg_get(training_cfg, "mesh_time_eps", 1e-5)
    # 評価間隔は_should_evaluate関数内でtraining_cfgから取得される
    # FMOGG整合: スケジューラとEMA
    scheduler = _cfg_get(training_cfg, "scheduler", "none")
    ema_decay = _cfg_get(training_cfg, "ema_decay", 0.0)
    eps = _cfg_get(training_cfg, "eps", 1e-8)
    early_stop_patience = _cfg_get(training_cfg, "early_stop_patience", 0)
    early_stop_after = _cfg_get(training_cfg, "early_stop_after", 0)
    early_stop_metric = _cfg_get(training_cfg, "early_stop_metric", None)
    select_best_checkpoint = _cfg_get(training_cfg, "select_best_checkpoint", False)
    best_checkpoint_metric = _cfg_get(training_cfg, "best_checkpoint_metric", "w2_distance")
    # best checkpoint 選択への step gate: global_step < best_checkpoint_after の
    # step は未収束とみなし best 選択対象から除外する。デフォルト 0 でガード無効
    # (後方互換)。実験スクリプトで ++training.best_checkpoint_after=25000 を注入。
    best_checkpoint_after = int(_cfg_get(training_cfg, "best_checkpoint_after", 0))
    supported_checkpoint_metrics = {"w2_distance", "nll_mean"}
    if early_stop_metric is not None and early_stop_metric not in supported_checkpoint_metrics:
        raise ValueError(
            f"Unsupported early_stop_metric={early_stop_metric!r}. "
            "Supported metrics are 'w2_distance' and 'nll_mean'."
        )
    if select_best_checkpoint and best_checkpoint_metric not in supported_checkpoint_metrics:
        raise ValueError(
            f"Unsupported best_checkpoint_metric={best_checkpoint_metric!r}. "
            "Supported metrics are 'w2_distance' and 'nll_mean'."
        )

    # manifold_typeからvelocity_typeを自動決定
    # manifold_typeはcfg.datasetから取得（geom_dictに文字列を入れるとJIT非互換のため）
    # sphere/torus/graph: manifold_typeを強制（YAML設定を無視）
    # mesh: YAML設定のvelocity_typeを許容
    if manifold_type == "sphere":
        velocity_type = "sphere"
    elif manifold_type == "torus":
        velocity_type = "torus"
    elif manifold_type == "graph":
        velocity_type = "graph"
    else:
        # mesh: training YAMLのvelocity_type設定を使用（デフォルト: spectral）
        velocity_type_cfg = _cfg_get(training_cfg, "velocity_type", None)
        velocity_type = velocity_type_cfg if velocity_type_cfg is not None else "spectral"

    eval_num_steps = _cfg_get(evaluation_cfg, "num_steps", DEFAULT_EVAL_ODE_STEPS)  # FMOGG論文: 評価時1000ステップ
    # High-dimensional simple-manifold NLL uses Jacobian-trace evaluation in the
    # ambient dimension. That is mathematically fine but operationally heavy, so
    # we default to Hutchinson/Rademacher for both training-time and final
    # evaluation and let experiments opt into exact mode explicitly.
    div_mode_training = _cfg_get(evaluation_cfg, "div_mode_training", "rademacher")
    div_mode_final = _cfg_get(evaluation_cfg, "div_mode_final", "rademacher")
    compute_nll_training = _cfg_get(evaluation_cfg, "compute_nll_training", True)
    compute_w2_training = _cfg_get(evaluation_cfg, "compute_w2_training", True)
    w2_max_samples = _cfg_get(evaluation_cfg, "w2_max_samples", None)
    eval_batch_size = _cfg_get(evaluation_cfg, "val_batch_size", None)
    fresh_source_each_step = _cfg_get(training_cfg, "fresh_source_each_step", False)
    fresh_wrapped_target_each_step = _cfg_get(training_cfg, "fresh_wrapped_target_each_step", False)
    # 後方互換性: div_modeが設定されている場合はそれを優先
    eval_div_mode_legacy = _cfg_get(evaluation_cfg, "div_mode", None)
    precision_mode = _cfg_get(evaluation_cfg, "precision_mode", "standard")

    if early_stop_metric == "nll_mean" and not compute_nll_training:
        raise ValueError("early_stop_metric='nll_mean' requires evaluation.compute_nll_training=true")
    if select_best_checkpoint and best_checkpoint_metric == "nll_mean" and not compute_nll_training:
        raise ValueError("best_checkpoint_metric='nll_mean' requires evaluation.compute_nll_training=true")

    # test_source/test_targetはmain.pyで使用されるため、ここでは無視
    (source, target, val_source, val_target, _, _,
     vertices, faces) = _unpack_mesh_data(mesh_data)
    if source is None or target is None:
        raise ValueError("source/target が mesh_data に含まれていません。")
    source = jnp.asarray(source)
    target = jnp.asarray(target)

    # 検証データの設定（後方互換性: val_source/val_targetがNoneの場合はsource/targetを使用）
    if val_source is not None and val_target is not None:
        val_source = jnp.asarray(val_source)
        val_target = jnp.asarray(val_target)
    else:
        val_source = source
        val_target = target

    # mesh_area: 多様体タイプに応じた体積（NLL正規化用）
    # NOTE: mesh_areaはevaluate_metrics（meshパス）でのみ使用される。
    #       sphere/torusはevaluate_metrics_manifoldを使用し、mesh_areaを参照しない。
    if manifold_type == "mesh":
        vertices = jnp.asarray(vertices) if vertices is not None else geom_dict.get("vertices")
        faces = jnp.asarray(faces) if faces is not None else geom_dict.get("faces")
        mesh_area = compute_mesh_area(vertices, faces)
    elif manifold_type == "sphere":
        mesh_area = 4.0 * jnp.pi  # S^2一様測度
    elif manifold_type == "torus":
        # T^dはevaluate_metrics_manifold → compute_nll_torusでlog-domain計算するため
        # mesh_areaは不使用。(2π)^dim は dim>709 で Python float overflow するためダミー値。
        mesh_area = 1.0
    else:
        mesh_area = 1.0  # fallback

    # sphere/torus: 固有関数評価器をJITフィルタ前に設定
    # manifold_type/dim/n_eigenvectorsをクロージャにバインドし、
    # JIT内のinterpolate_eigenfunctionsで解析的評価を使用できるようにする
    from core.interpolation import set_eigfn_evaluator
    set_eigfn_evaluator(geom_dict)

    # JIT互換: geom_dictからnon-array型（manifold_type文字列等）を除去
    # manifold_typeは上記set_eigfn_evaluatorで事前バインド済み
    # 評価・訓練の全パスでJIT安全なgeom_dictを使用する
    geom_dict = {k: v for k, v in geom_dict.items()
                 if isinstance(v, (jnp.ndarray, int, float))}
    geometry = geom_dict if velocity_type == "spectral" else None

    # ステップベース訓練: n_stepsから必要なデータパス数を算出
    n_samples = source.shape[0]
    n_steps = _cfg_get(training_cfg, "n_steps", 30000)
    steps_per_epoch = (n_samples + batch_size - 1) // batch_size  # ceil division
    n_epochs_needed = -(-n_steps // steps_per_epoch)  # ceil division
    total_steps = n_steps if scheduler != "none" else None

    optimizer = _create_optimizer(
        learning_rate=learning_rate,
        optimizer_name=optimizer_name,
        weight_decay=weight_decay,
        grad_clip=grad_clip,
        scheduler=scheduler,
        total_steps=total_steps,
        eps=eps,
    )
    opt_state = optimizer.init(params)

    # EMAパラメータの初期化（Chen official repo準拠: 評価専用）
    # jax.lax.cond使用のため、ema_decay==0でも初期化が必要（更新はされない）
    # tree_map + 恒等関数でparamsのディープコピーを作成
    # 単純な代入(ema_params = params)は参照コピーとなり、EMA更新時にparamsも変更されてしまう
    ema_params = jax.tree_util.tree_map(lambda x: x, params)
    ema_updates = jnp.asarray(0, dtype=jnp.int32)

    train_step_fn = create_train_step(
        model,
        optimizer,
        velocity_type=velocity_type,
        geometry=geometry,
        mesh_nsteps=mesh_nsteps,
        mesh_time_eps=mesh_time_eps,
    )
    # EMA decayをscan関数に渡す（ステップごとのEMA更新のため）
    scan_epoch_fn = _create_scan_epoch(train_step_fn, ema_decay=ema_decay)

    # マッチング関数を事前バッチ化（再トレース誘発防止のためループ外で1回のみ）
    n_eigenfunctions = geom_dict["eigenvalues"].shape[0]
    secondary_iters = _cfg_get(strategy_cfg, "secondary_iters", 1000)
    weight_type = _cfg_get(strategy_cfg, "weight_type", "biharmonic")
    iter_budget = _cfg_get(strategy_cfg, "iter_budget", 100)
    eps_matching = _cfg_get(strategy_cfg, "eps", 0.01)
    tau_temperature = _cfg_get(strategy_cfg, "tau_temperature", 1.0)
    pair_sampler_strategy = False
    batched_matching_fn = create_batched_matching_fn(
        matching_fn, geom_dict, spectral_weights,
        n_eigenfunctions, secondary_iters, weight_type,
        iter_budget, eps_matching, tau_temperature,
    )
    w_prev = None

    fresh_source_kind = None
    if fresh_source_each_step:
        source_distribution = mesh_data.get("source_distribution", "uniform")
        if source_distribution not in (None, "uniform"):
            raise ValueError(
                "training.fresh_source_each_step=true currently supports only "
                f"uniform base distributions, got {source_distribution!r}"
            )
        if manifold_type == "sphere":
            fresh_source_kind = "sphere_uniform"
        elif manifold_type == "torus":
            fresh_source_kind = "torus_uniform"
        else:
            raise ValueError(
                "training.fresh_source_each_step=true is supported only for "
                f"sphere/torus, got manifold_type={manifold_type!r}"
            )

    fresh_target_kind = None
    wrapped_gaussian_centers = None
    wrapped_gaussian_scale = 0.2
    wrapped_gaussian_n_mixtures = 1
    if fresh_wrapped_target_each_step:
        dataset_name = str(_cfg_get(dataset_cfg, "name", ""))
        if not dataset_name.startswith("wrapped_torus"):
            raise ValueError(
                "training.fresh_wrapped_target_each_step=true is only valid for wrapped_torus datasets"
            )
        wrapped_gaussian_centers = mesh_data.get("wrapped_gaussian_centers")
        if wrapped_gaussian_centers is None:
            raise ValueError(
                "training.fresh_wrapped_target_each_step=true requires "
                "'wrapped_gaussian_centers' in mesh_data"
            )
        fresh_target_kind = "wrapped_gaussian"
        wrapped_gaussian_scale = float(_cfg_get(dataset_cfg, "scale", 0.2))
        wrapped_gaussian_n_mixtures = int(_cfg_get(dataset_cfg, "n_mixtures", 1))

    # 時間計測記録の初期化
    # - compile_time: main.pyから渡される（データ読込 + モデル初期化 + JITコンパイル）
    # - train_times: 各エポックの純粋な訓練時間
    # - match_times: 各エポックのマッチング計算時間（train_timesの内訳）
    # - eval_times: 評価時間（エポック番号がキー）
    time_records: Dict[str, Any] = {
        "compile_time": compile_time,
        "train_times": [],
        "match_times": [],
        "eval_times": {},
    }

    log_matching_indices = _cfg_get(training_cfg, "log_matching_indices", False)

    metrics: Dict[str, Any] = {"loss_history": [], "evaluation": []}
    # 時間制限メタデータの初期化（time_limit_seconds未使用時もキーが存在するように）
    metrics["time_limit_reached"] = False
    metrics["time_limit_step"] = None
    metrics["time_limit_elapsed"] = None
    if log_matching_indices:
        if pair_sampler_strategy:
            metrics["pair_indices"] = []
        else:
            metrics["matching_indices"] = []

    # velocity_fieldを1回だけ生成（paramsはvelocity_fieldの明示引数として渡す）
    # これによりparamsが変わってもJIT再コンパイルが発生しない
    if manifold_type in ("sphere", "torus", "graph"):
        velocity_field = _make_velocity_field_manifold(model)
    else:
        velocity_field = _make_velocity_field(model, geometry)

    # early stopping用ベスト値追跡変数
    best_nll = float('inf')
    best_w2 = float('inf')
    # checkpoint 選択用 baseline (early-stop 用 best_nll/best_w2 とは分離)。
    # best_checkpoint_after の gate を通過した step のみと比較・更新するため、
    # gate 前 step が best_nll を先に更新しても gate 後 step が正しく改善判定される。
    best_checkpoint_value = float('inf')
    no_improve_count = 0
    best_eval_step = None
    best_val_w2_distance = None
    best_val_nll_mean = None
    best_eval_params = None

    global_step = 0
    time_limit_stopped = False
    for data_pass in range(n_epochs_needed):
        steps_remaining = n_steps - global_step
        if steps_remaining <= 0:
            break
        steps_this_pass = min(steps_per_epoch, steps_remaining)

        # 時間制限チェック（compile_time/eval_timeは含まない、純粋な訓練時間のみ）
        if time_limit_seconds is not None and time_records["train_times"]:
            cumulative_train_time = sum(time_records["train_times"])
            if cumulative_train_time >= time_limit_seconds:
                logger.info(
                    "Time limit reached: %.1fs >= %.1fs at step %d",
                    cumulative_train_time, time_limit_seconds, global_step,
                )
                metrics["time_limit_reached"] = True
                metrics["time_limit_step"] = global_step
                metrics["time_limit_elapsed"] = cumulative_train_time
                time_limit_stopped = True
                break

        key, match_key = jax.random.split(key)
        key, epoch_key = jax.random.split(key)

        # 訓練時間計測開始
        train_start = time.perf_counter()

        # EMAパラメータもscan内で更新される（ステップごと、Chen official repo準拠）
        # w_prev は _run_epoch から返され、次エポックへ伝搬される。
        # STP 戦略: w_prev = 最終バッチの w_star (K,) — transferability warm-start
        # 非STP 戦略: w_prev = None — 変化なし
        # エポック間の w_prev 伝搬により、inner optimization の収束が高速化される。
        params, opt_state, avg_loss, ema_params, ema_updates, match_elapsed, matched_indices, w_prev = _run_epoch(
            params, opt_state, source, target, batch_size,
            batched_matching_fn,
            match_key, epoch_key, geometry, scan_epoch_fn,
            ema_params, ema_updates,
            w_prev=w_prev,
            max_batches=steps_this_pass,
            fresh_source_kind=fresh_source_kind,
            fresh_target_kind=fresh_target_kind,
            wrapped_gaussian_centers=wrapped_gaussian_centers,
            wrapped_gaussian_scale=wrapped_gaussian_scale,
            wrapped_gaussian_n_mixtures=wrapped_gaussian_n_mixtures,
            pair_sampler_strategy=pair_sampler_strategy,
        )
        if log_matching_indices:
            # GPU→CPUへ即時転送してデバイスメモリを解放
            if pair_sampler_strategy:
                metrics["pair_indices"].append(matched_indices.tolist())
            else:
                metrics["matching_indices"].append(matched_indices.tolist())

        # JAX非同期実行完了を待ってから計測終了
        # pytree対応: jax.tree_util.tree_mapで統一的にblock_until_ready
        jax.tree_util.tree_map(lambda x: x.block_until_ready(), params)
        train_elapsed = time.perf_counter() - train_start
        time_records["train_times"].append(train_elapsed)
        time_records["match_times"].append(match_elapsed)

        global_step += steps_this_pass

        metrics["loss_history"].append(float(avg_loss))

        # ステップベースログ
        log_msg = (
            f"[Step {global_step}/{n_steps}]"
            f" loss={float(avg_loss):.4f}"
            f" time={train_elapsed:.2f}s"
        )

        if _should_evaluate(global_step, n_steps, steps_this_pass, training_cfg):
            key, eval_key = jax.random.split(key)
            eval_data_key, eval_metric_key = jax.random.split(eval_key)
            eval_source, eval_target = _select_validation_eval_pair(
                cfg, mesh_data, val_source, val_target, eval_data_key
            )

            # 評価時間計測開始
            eval_start = time.perf_counter()

            # div_mode選択: デフォルトはexact、設定により訓練中のみrademacher可
            # 後方互換性: div_mode（レガシー）が設定されている場合はそれを優先
            is_final = global_step >= n_steps
            if eval_div_mode_legacy is not None:
                current_div_mode = eval_div_mode_legacy
            elif is_final:
                current_div_mode = div_mode_final
            else:
                current_div_mode = div_mode_training

            # 評価時はEMAパラメータを使用（FMOGG準拠、ema_decay > 0の場合のみ）
            eval_params = ema_params if ema_decay > 0 else params
            if manifold_type == "graph":
                # graph: Phase1ではNLL/W2評価をスキップ（mesh ODE/projx非対応）
                # lossのみ記録
                eval_result = {
                    "nll_mean": float("nan"),
                    "w2_distance": float("nan"),
                }
            elif manifold_type in ("sphere", "torus"):
                eval_result = evaluate_metrics_manifold(
                    velocity_field, eval_params, geom_dict,
                    eval_source, eval_target, manifold_type,
                    div_mode=current_div_mode, num_steps=eval_num_steps,
                    key=eval_metric_key,
                    compute_nll_metric=compute_nll_training,
                    compute_w2_metric=compute_w2_training,
                    w2_max_samples=w2_max_samples,
                    eval_batch_size=eval_batch_size,
                )
            else:
                eval_result = evaluate_metrics(
                    velocity_field, eval_params, geom_dict, eval_source, eval_target,
                    mesh_area, current_div_mode, eval_num_steps, eval_metric_key,
                    precision_mode=precision_mode,
                    compute_nll_metric=compute_nll_training,
                )

            # 評価時間計測終了
            eval_elapsed = time.perf_counter() - eval_start
            time_records["eval_times"][global_step] = eval_elapsed

            metrics["evaluation"].append(
                {"step": global_step, "data_pass": data_pass + 1, **eval_result}
            )

            nll_log_value = "skipped" if eval_result.get("nll_skipped") else f"{eval_result['nll_mean']:.2f}"
            log_msg += (
                f" | eval: nll={nll_log_value}"
                f" w2={eval_result['w2_distance']:.3f}"
                f" ({eval_elapsed:.1f}s)"
            )
            if "integ_error" in eval_result:
                # Simple-manifold path (sphere / torus): Chen-Lipman reference
                # repo projects only once after adaptive integration and logs
                # the residual manifold drift. We surface the same scalar here
                # so experiment logs and CSV history expose solver accuracy.
                log_msg += f" integ_err={eval_result['integ_error']:.2e}"
            if eval_result.get("nll_failed"):
                log_msg += f" nll_status=failed reason={eval_result.get('nll_error', 'unknown')}"

            logger.info(
                "[Eval step %d/%d] data_pass=%d nll=%s w2=%.6f eval_time=%.2fs",
                global_step,
                n_steps,
                data_pass + 1,
                "skipped" if eval_result.get("nll_skipped") else f"{float(eval_result['nll_mean']):.6f}",
                float(eval_result["w2_distance"]),
                eval_elapsed,
            )

            w2_improved = eval_result["w2_distance"] < best_w2
            nll_improved = math.isfinite(eval_result["nll_mean"]) and eval_result["nll_mean"] < best_nll
            if math.isfinite(eval_result["nll_mean"]):
                best_nll = min(best_nll, eval_result["nll_mean"])
            if w2_improved:
                best_w2 = eval_result["w2_distance"]

            if best_checkpoint_metric == "nll_mean":
                best_metric_improved = nll_improved
            else:
                best_metric_improved = w2_improved

            # best checkpoint 選択: step gate (global_step >= best_checkpoint_after)
            # を通過した step のみを対象に、分離 baseline best_checkpoint_value と
            # 比較する。early-stop 用 best_nll/best_w2 とは独立。
            if select_best_checkpoint and global_step >= best_checkpoint_after:
                ckpt_value = (
                    eval_result["nll_mean"]
                    if best_checkpoint_metric == "nll_mean"
                    else eval_result["w2_distance"]
                )
                ckpt_improved = (
                    math.isfinite(ckpt_value) and ckpt_value < best_checkpoint_value
                )
                if ckpt_improved:
                    best_checkpoint_value = float(ckpt_value)
                    best_eval_step = global_step
                    best_val_w2_distance = float(eval_result["w2_distance"])
                    best_val_nll_mean = float(eval_result["nll_mean"])
                    best_eval_params = eval_params

            if best_metric_improved:
                logger.info(
                    "[Best eval update] metric=%s step=%d w2=%.6f nll=%s",
                    best_checkpoint_metric,
                    global_step,
                    float(eval_result["w2_distance"]),
                    "skipped" if eval_result.get("nll_skipped") else f"{float(eval_result['nll_mean']):.6f}",
                )

            if early_stop_patience > 0 and global_step > early_stop_after:
                if early_stop_metric == "nll_mean":
                    improved = nll_improved
                elif early_stop_metric == "w2_distance":
                    improved = w2_improved
                else:
                    # 後方互換:
                    # - sphere / torus は従来どおり W2
                    # - それ以外は NLL または W2 のどちらか
                    improved = w2_improved if manifold_type in ("sphere", "torus") else (nll_improved or w2_improved)
                if improved:
                    no_improve_count = 0
                else:
                    no_improve_count += 1
                    log_msg += f" | no_improve={no_improve_count}/{early_stop_patience}"
                logger.info(
                    "[Early-stop monitor] metric=%s step=%d improved=%s no_improve=%d/%d best_w2=%.6f best_nll=%.6f",
                    early_stop_metric or ("w2_distance" if manifold_type in ("sphere", "torus") else "either"),
                    global_step,
                    "yes" if improved else "no",
                    no_improve_count,
                    early_stop_patience,
                    float(best_w2),
                    float(best_nll),
                )
                if no_improve_count >= early_stop_patience:
                    logger.info(
                        "Early stopping at step %d: no improvement for %d evaluations",
                        global_step, early_stop_patience,
                    )
                    metrics["early_stopped"] = True
                    metrics["early_stopped_step"] = global_step
                    logger.info(log_msg)
                    break

        logger.info(log_msg)

        # 総ステップ数に達したら終了
        if global_step >= n_steps:
            break

    # 時間制限で停止した場合、最終ステップが未評価なら評価を実行
    # skip_final_eval=Trueの場合は強制最終評価もスキップ（速度測定用）
    skip_final_eval = _cfg_get(training_cfg, "skip_final_eval", False)
    if time_limit_stopped and not skip_final_eval:
        last_eval_step = metrics["evaluation"][-1]["step"] if metrics["evaluation"] else -1
        if last_eval_step != global_step:
            logger.info("Time-limit exit: forcing final evaluation at step %d", global_step)
            key, eval_key = jax.random.split(key)
            eval_data_key, eval_metric_key = jax.random.split(eval_key)
            eval_source, eval_target = _select_validation_eval_pair(
                cfg, mesh_data, val_source, val_target, eval_data_key
            )
            eval_start = time.perf_counter()

            if eval_div_mode_legacy is not None:
                current_div_mode = eval_div_mode_legacy
            else:
                current_div_mode = div_mode_final

            eval_params = ema_params if ema_decay > 0 else params
            if manifold_type in ("sphere", "torus"):
                eval_result = evaluate_metrics_manifold(
                    velocity_field, eval_params, geom_dict,
                    eval_source, eval_target, manifold_type,
                    div_mode=current_div_mode, num_steps=eval_num_steps,
                    key=eval_metric_key,
                    compute_nll_metric=compute_nll_training,
                    compute_w2_metric=compute_w2_training,
                    w2_max_samples=w2_max_samples,
                    eval_batch_size=eval_batch_size,
                )
            else:
                eval_result = evaluate_metrics(
                    velocity_field, eval_params, geom_dict, eval_source, eval_target,
                    mesh_area, current_div_mode, eval_num_steps, eval_metric_key,
                    precision_mode=precision_mode,
                    compute_nll_metric=compute_nll_training,
                )
            eval_elapsed = time.perf_counter() - eval_start
            time_records["eval_times"][global_step] = eval_elapsed

            metrics["evaluation"].append(
                {"step": global_step, "data_pass": data_pass, **eval_result}
            )
            final_nll_log_value = "skipped" if eval_result.get("nll_skipped") else f"{eval_result['nll_mean']:.2f}"
            final_log_msg = (
                f"Final eval (time-limit): nll={final_nll_log_value}"
                f" w2={eval_result['w2_distance']:.3f}"
                f" ({eval_elapsed:.1f}s)"
            )
            if "integ_error" in eval_result:
                final_log_msg += f" integ_err={eval_result['integ_error']:.2e}"
            if eval_result.get("nll_failed"):
                final_log_msg += f" nll_status=failed reason={eval_result.get('nll_error', 'unknown')}"
            logger.info(final_log_msg)

    # EMAパラメータをmetricsに含める（テスト検証用、ema_decay > 0の場合のみ意味がある）
    if ema_decay > 0:
        metrics["ema_params"] = ema_params
        metrics["ema_updates"] = int(jax.device_get(ema_updates))

    if select_best_checkpoint:
        metrics["best_eval_step"] = best_eval_step
        metrics["best_val_w2_distance"] = best_val_w2_distance
        metrics["best_val_nll_mean"] = best_val_nll_mean
        metrics["selection_metric"] = best_checkpoint_metric
        if best_eval_params is not None:
            metrics["best_eval_params"] = best_eval_params

    # 時間計測記録をmetricsに追加
    metrics["time_records"] = time_records

    # early_stopping未発動時のフォールバック
    metrics.setdefault("early_stopped", False)
    metrics.setdefault("early_stopped_step", None)
    metrics["completed_planned_iterations"] = bool(global_step >= n_steps)

    return params, opt_state, metrics
