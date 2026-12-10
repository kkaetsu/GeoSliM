"""NLL計算モジュール.

Backward ODE積分によるNLL計算とメッシュ面積計算を提供する。

評価方針は Chen & Lipman 2023 と reference repo に合わせて分ける:

- Mesh / general geometry:
  Euler固定ステップ + 各ステップ後projx
- Sphere / flat torus:
  adaptive dopri5 + 最終時点のみprojx
"""
import logging
from functools import partial
from typing import Any, Callable, Dict, Optional, Tuple

import jax
import jax.numpy as jnp

from core.projection import projx, projx_local
from evaluation.ode_solver import solve_ode

logger = logging.getLogger(__name__)


def _robust_nll_stats(nll_all: jnp.ndarray) -> Dict[str, Any]:
    """nll_all からロバスト統計 (median/quantile/max/outlier) を算出する.

    exact ambient Jacobian trace の未収束 heavy-tail で平均 NLL が外れ値に
    汚染されるため、mean とは別に分布のロバスト指標を併記する。

    outlier_count は p95 を厳密に超える (`>`) サンプル数。NaN は規約F に従い
    サニタイズせず、jnp.median/quantile/max を通じてそのまま伝播させる。

    Returns:
        nll_median / nll_p05 / nll_p95 / nll_max を float、outlier_count を int
        にした dict。JSON シリアライズのため純 Python 型に変換する。
    """
    nll_p95 = jnp.quantile(nll_all, 0.95)
    return {
        "nll_median": float(jnp.median(nll_all)),
        "nll_p05": float(jnp.quantile(nll_all, 0.05)),
        "nll_p95": float(nll_p95),
        "nll_max": float(jnp.max(nll_all)),
        "outlier_count": int(jnp.sum(nll_all > nll_p95)),
    }


def _is_expected_simple_manifold_solver_failure(exc: RuntimeError) -> bool:
    """simple-manifold NLL が soft-fail してよい solver failure だけを判定する.

    学習を継続してよいのは、adaptive solver が stiff field で step budget に
    到達したような数値 failure に限る。shape mismatch などの本物の実装バグは
    握り潰さず、そのまま再送出する。
    """
    if not isinstance(exc, RuntimeError):
        return False

    message = str(exc)
    expected_markers = (
        "maximum number of solver steps was reached",
        "max_steps",
    )
    return any(marker in message for marker in expected_markers)


def _output_and_div(
    vecfield,
    x: jnp.ndarray,
    v: Optional[jnp.ndarray] = None,
    div_mode: str = "exact",
    face_idx: Optional[jnp.ndarray] = None,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """速度場の出力とダイバージェンスを計算.

    exact: ヤコビアントレース（正確だがO(D^2)）
    rademacher: Hutchinson VJP推定（高速、大規模向け）

    face_idx提供時: vecfieldは2引数 (x_, fi) → v を想定。
    face_idxなし時: vecfieldは1引数 (x_) → v を想定（従来動作）。
    """
    if face_idx is not None:
        # vecfield is 2-arg: (x_, fi) -> v
        if div_mode == "exact":
            def single_div(xi, fi):
                J = jax.jacobian(lambda x_: vecfield(x_, fi))(xi)
                return jnp.trace(J)

            dx = jax.vmap(vecfield, in_axes=(0, 0))(x, face_idx)
            div = jax.vmap(single_div, in_axes=(0, 0))(x, face_idx)
        else:  # rademacher
            # face_idxをclosureキャプチャし定数扱い
            dx, vjpfunc = jax.vjp(lambda x_: vecfield(x_, face_idx), x)
            # VJPのcotangentは出力dtype必須（bf16出力モデル対応）。±1のRademacher
            # probeはbfloat16でも正確に表現されるため推定値は変わらない。
            vJ = vjpfunc(v.astype(dx.dtype))[0]
            div = jnp.sum(vJ * v, axis=-1)
    else:
        # vecfield is 1-arg: (x_) -> v（従来動作）
        if div_mode == "exact":
            def single_div(xi: jnp.ndarray) -> jnp.ndarray:
                J = jax.jacobian(vecfield)(xi)
                return jnp.trace(J)

            dx = vecfield(x)
            div = jax.vmap(single_div)(x)
        else:  # rademacher
            dx, vjpfunc = jax.vjp(vecfield, x)
            # VJPのcotangentは出力dtype必須（bf16出力モデル対応）。±1のRademacher
            # probeはbfloat16でも正確に表現されるため推定値は変わらない。
            vJ = vjpfunc(v.astype(dx.dtype))[0]
            div = jnp.sum(vJ * v, axis=-1)
    return dx, div


def compute_mesh_area(vertices: jnp.ndarray, faces: jnp.ndarray) -> float:
    """メッシュの総表面積を計算する.

    Args:
        vertices: 頂点座標 (V, 3)
        faces: 面インデックス (F, 3)

    Returns:
        総表面積 (スカラー)
    """
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]

    cross = jnp.cross(v1 - v0, v2 - v0)
    areas = 0.5 * jnp.linalg.norm(cross, axis=-1)
    return float(jnp.sum(areas))


def compute_nll(
    velocity_field: Callable,
    x1: jnp.ndarray,
    mesh_area: float,
    geom_dict: Dict[str, Any],
    *,
    params: Any,
    div_mode: str = "exact",
    num_steps: int = 1000,
    use_projx: bool = True,
    key: Optional[jax.Array] = None,
    projx_interval: int = 1,
    distance_threshold: float = 1e10,
) -> jnp.ndarray:
    """Euler固定ステップによるNLL計算（FMOGG準拠）.

    t=1からt=0へ逆向きODE積分し、log尤度を求める。
    NLL = -(log_p0 + logdetjac), log_p0 = -log(mesh_area)

    Args:
        velocity_field: 速度場関数 (params, t, x) -> dx
        x1: ターゲット点 (N, 3)
        mesh_area: メッシュ総表面積
        geom_dict: 幾何情報辞書（projx用）
        params: モデルパラメータ（JAX PyTree、keyword-only）
        div_mode: "exact" or "rademacher"（大規模向け推奨）
        num_steps: Eulerステップ数（FMOGG準拠: 1000）
        use_projx: 各ステップ後にprojxを適用するか
        key: 乱数キー（rademacherモード時）
        projx_interval: projx適用間隔（1=毎ステップ）
        distance_threshold: 距離閾値（将来の拡張用、デフォルト無効）

    Returns:
        NLL値 (N,)

    Raises:
        ValueError: 入力が不正な場合
    """
    # 入力検証（Fail fast、JIT外で実行）
    if mesh_area <= 0:
        raise ValueError(
            f"mesh_area must be positive, got {mesh_area}. "
            "Check mesh vertices/faces for degenerate triangles."
        )

    if use_projx:
        if geom_dict is None:
            raise ValueError("geom_dict is required when use_projx=True")
        required_keys = ["face_vertex_0", "face_vertex_1", "face_vertex_2"]
        missing = [k for k in required_keys if k not in geom_dict]
        if missing:
            raise ValueError(f"geom_dict missing required keys: {missing}")

    if x1.shape[-1] != 3:
        raise ValueError(f"x1 must be 3D points, got shape {x1.shape}")

    # JIT化された内部実装を呼び出し
    if use_projx:
        return _compute_nll_with_projx(
            velocity_field, params, x1, mesh_area, geom_dict, div_mode, num_steps, key,
            projx_interval, distance_threshold
        )
    else:
        return _compute_nll_without_projx(
            velocity_field, params, x1, mesh_area, div_mode, num_steps, key
        )


@partial(jax.jit, static_argnames=("velocity_field", "div_mode", "num_steps", "projx_interval"))
def _compute_nll_with_projx(
    velocity_field: Callable,
    params: Any,
    x1: jnp.ndarray,
    mesh_area: float,
    geom_dict: Dict[str, Any],
    div_mode: str,
    num_steps: int,
    key: Optional[jax.Array],
    projx_interval: int = 1,
    distance_threshold: float = 1e10,
) -> jnp.ndarray:
    """projxあり版のNLL計算（JIT化、適応型projx対応）"""
    return _compute_nll_impl(
        velocity_field, params, x1, mesh_area, geom_dict, div_mode, num_steps, key, True,
        projx_interval, distance_threshold
    )


@partial(jax.jit, static_argnames=("velocity_field", "div_mode", "num_steps"))
def _compute_nll_without_projx(
    velocity_field: Callable,
    params: Any,
    x1: jnp.ndarray,
    mesh_area: float,
    div_mode: str,
    num_steps: int,
    key: Optional[jax.Array],
) -> jnp.ndarray:
    """projxなし版のNLL計算（JIT化）"""
    return _compute_nll_impl(
        velocity_field, params, x1, mesh_area, None, div_mode, num_steps, key, False
    )


def _compute_nll_impl(
    velocity_field: Callable,
    params: Any,
    x1: jnp.ndarray,
    mesh_area: float,
    geom_dict: Optional[Dict[str, Any]],
    div_mode: str,
    num_steps: int,
    key: Optional[jax.Array],
    use_projx: bool,
    projx_interval: int = 1,
    distance_threshold: float = 1e10,  # noqa: ARG001  # 将来の拡張用
) -> jnp.ndarray:
    """NLL計算の内部実装（lax.scan使用）"""
    N = x1.shape[0]
    D = 3  # メッシュは3D

    # Rademacherベクトル生成
    if div_mode == "rademacher":
        if key is None:
            key = jax.random.PRNGKey(0)
        v = jax.random.randint(key, (N, D), 0, 2) * 2 - 1
        v = v.astype(x1.dtype)
    else:
        v = jnp.zeros((N, D), dtype=x1.dtype)  # exactモードではダミー

    # 拡張状態: [x (N, 3), logdetjac (N, 1)]
    y1 = jnp.concatenate([x1, jnp.zeros((N, 1))], axis=-1)

    # 時間ステップ配列 (t=1 → t=0)
    ts = jnp.linspace(1.0, 0.0, num_steps + 1)

    if use_projx:
        # 初回: 全面探索でface_idxを取得
        init_proj = projx(geom_dict, x1)
        init_face_idx = init_proj['face_idx']  # (N,)
        face_neighbors = geom_dict['face_neighbors']

        def euler_step(carry, t_idx):
            """1ステップのEuler積分 + projx_local（間隔ベース）"""
            y, last_proj_step, face_idx = carry
            t0 = ts[t_idx]
            dt = ts[t_idx + 1] - t0  # 負の値（逆向き積分）

            x = y[..., :D]
            # face_idx付き2引数vecfield: projx全面探索をスキップ
            vecfield_t = lambda x_, fi: velocity_field(params, t0, x_, face_idx=fi)
            dx, div = _output_and_div(
                vecfield_t, x, v=v, div_mode=div_mode, face_idx=face_idx
            )

            dy = jnp.concatenate([dx, div[..., None]], axis=-1)
            y_new = y + dt * dy

            x_new = y_new[..., :D]
            # 初回または間隔条件でprojx実行
            should_projx = (t_idx == 0) | ((t_idx - last_proj_step) >= projx_interval)

            def do_projx(args):
                x_in, prev_step, fi = args
                result = projx_local(geom_dict, x_in, fi, face_neighbors)
                # dtype一致: t_idxとface_idxの型を入力carryに合わせる
                return result['projected_points'], t_idx.astype(prev_step.dtype), result['face_idx'].astype(fi.dtype)

            def skip_projx(args):
                return args

            x_proj, new_proj_step, new_face_idx = jax.lax.cond(
                should_projx, do_projx, skip_projx,
                (x_new, last_proj_step, face_idx)
            )
            y_new = jnp.concatenate([x_proj, y_new[..., D:]], axis=-1)

            return (y_new, new_proj_step, new_face_idx), None

        # lax.scanで全ステップを積分
        # 初期状態: (y1, last_proj_step=-projx_interval, face_idx) で初回にprojx実行を保証
        step_indices = jnp.arange(num_steps)
        (y_final, _, _), _ = jax.lax.scan(
            euler_step, (y1, jnp.int32(-projx_interval), init_face_idx), step_indices
        )
    else:
        def euler_step(carry, t_idx):
            """1ステップのEuler積分（projxなし）"""
            y, last_proj_step = carry
            t0 = ts[t_idx]
            dt = ts[t_idx + 1] - t0

            x = y[..., :D]
            vecfield_t = lambda x_: velocity_field(params, t0, x_)
            dx, div = _output_and_div(vecfield_t, x, v=v, div_mode=div_mode)

            dy = jnp.concatenate([dx, div[..., None]], axis=-1)
            y_new = y + dt * dy

            return (y_new, last_proj_step), None

        step_indices = jnp.arange(num_steps)
        (y_final, _), _ = jax.lax.scan(
            euler_step, (y1, -projx_interval), step_indices
        )

    # 最終状態からNLL計算
    logdetjac = y_final[..., -1]
    log_p0 = -jnp.log(mesh_area)
    logp1 = log_p0 + logdetjac
    nll = -logp1

    return nll


def compute_nll_with_projx_count(
    velocity_field: Callable,
    x1: jnp.ndarray,
    mesh_area: float,
    geom_dict: Dict[str, Any],
    *,
    params: Any,
    div_mode: str = "rademacher",
    num_steps: int = 100,
    key: Optional[jax.Array] = None,
    projx_interval: int = 1,
    distance_threshold: float = 1e10,
) -> Tuple[jnp.ndarray, int]:
    """NLL計算 + projx実行回数を返す（テスト用）.

    Returns:
        (nll, projx_count): NLL値 (N,) とprojx実行回数
    """
    # 入力検証
    if mesh_area <= 0:
        raise ValueError(f"mesh_area must be positive, got {mesh_area}")

    if geom_dict is None:
        raise ValueError("geom_dict is required")

    nll, projx_count_array = _compute_nll_with_count_impl(
        velocity_field, params, x1, mesh_area, geom_dict, div_mode, num_steps, key,
        projx_interval, distance_threshold
    )
    # JIT外でintに変換
    return nll, int(projx_count_array)


@partial(jax.jit, static_argnames=("velocity_field", "div_mode", "num_steps", "projx_interval"))
def _compute_nll_with_count_impl(
    velocity_field: Callable,
    params: Any,
    x1: jnp.ndarray,
    mesh_area: float,
    geom_dict: Dict[str, Any],
    div_mode: str,
    num_steps: int,
    key: Optional[jax.Array],
    projx_interval: int,
    distance_threshold: float,  # noqa: ARG001  # 将来の拡張用
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """NLL計算 + projx回数の内部実装（JIT化、テスト用）"""
    N = x1.shape[0]
    D = 3

    if div_mode == "rademacher":
        if key is None:
            key = jax.random.PRNGKey(0)
        v = jax.random.randint(key, (N, D), 0, 2) * 2 - 1
        v = v.astype(x1.dtype)
    else:
        v = jnp.zeros((N, D), dtype=x1.dtype)

    y1 = jnp.concatenate([x1, jnp.zeros((N, 1))], axis=-1)
    ts = jnp.linspace(1.0, 0.0, num_steps + 1)

    # 初回: 全面探索でface_idxを取得
    init_proj = projx(geom_dict, x1)
    init_face_idx = init_proj['face_idx']  # (N,)
    face_neighbors = geom_dict['face_neighbors']

    def euler_step_with_count(carry, t_idx):
        """Eulerステップ + projx_local + 実行フラグを返す"""
        y, last_proj_step, face_idx = carry
        dt = ts[t_idx + 1] - ts[t_idx]

        x = y[..., :D]
        # face_idx付き2引数vecfield: projx全面探索をスキップ
        vecfield_t = lambda x_, fi: velocity_field(params, ts[t_idx], x_, face_idx=fi)
        dx, div = _output_and_div(
            vecfield_t, x, v=v, div_mode=div_mode, face_idx=face_idx
        )

        dy = jnp.concatenate([dx, div[..., None]], axis=-1)
        y_new = y + dt * dy
        x_new = y_new[..., :D]

        should_projx = (t_idx == 0) | ((t_idx - last_proj_step) >= projx_interval)

        def do_projx(args):
            x_in, prev_step, fi = args
            result = projx_local(geom_dict, x_in, fi, face_neighbors)
            # dtype一致: t_idxとface_idxの型を入力carryに合わせる
            return result['projected_points'], t_idx.astype(prev_step.dtype), result['face_idx'].astype(fi.dtype)

        def skip_projx(args):
            return args

        x_proj, new_proj_step, new_face_idx = jax.lax.cond(
            should_projx, do_projx, skip_projx,
            (x_new, last_proj_step, face_idx)
        )
        y_new = jnp.concatenate([x_proj, y_new[..., D:]], axis=-1)

        return (y_new, new_proj_step, new_face_idx), should_projx.astype(jnp.int32)

    step_indices = jnp.arange(num_steps)
    (y_final, _, _), did_projx_array = jax.lax.scan(
        euler_step_with_count,
        (y1, jnp.int32(-projx_interval), init_face_idx),
        step_indices,
    )

    # NLL計算（_compute_nll_implと同一の計算式）
    logdetjac = y_final[..., -1]
    log_p0 = -jnp.log(mesh_area)
    logp1 = log_p0 + logdetjac
    nll = -logp1

    return nll, jnp.sum(did_projx_array)


# =============================================================================
# S^2 NLL計算（非メッシュ）
# =============================================================================


def _log_sphere_area(d: int) -> float:
    """S^{d-1} の表面積の対数を返す。

    |S^{d-1}| = 2 * π^{d/2} / Γ(d/2)
    log|S^{d-1}| = log(2) + (d/2)*log(π) - log(Γ(d/2))

    d=3 の場合: log(4π) ≈ 2.531

    Args:
        d: 埋め込み次元（S^{d-1} ⊂ R^d）
    """
    import scipy.special
    return float(
        jnp.log(2.0) + (d / 2.0) * jnp.log(jnp.pi) - scipy.special.gammaln(d / 2.0)
    )


def _log_vmf_normalizer(dim: int, kappa: float) -> float:
    """S^{dim-1} 上の vMF 正規化定数 log C_dim(kappa) を返す。"""
    import math
    import scipy.special

    if kappa < 0:
        raise ValueError(f"kappa must be non-negative, got {kappa}")
    if kappa == 0:
        return -_log_sphere_area(dim)

    nu = dim / 2.0 - 1.0
    scaled_bessel = scipy.special.ive(nu, kappa)
    if scaled_bessel <= 0 or not math.isfinite(float(scaled_bessel)):
        raise ValueError(
            f"Failed to evaluate scaled Bessel function for dim={dim}, kappa={kappa}"
        )
    return (
        nu * math.log(kappa)
        - (dim / 2.0) * math.log(2.0 * math.pi)
        - (math.log(float(scaled_bessel)) + kappa)
    )


def _make_sphere_base_logprob_fn(
    *,
    source_distribution: str = "uniform",
    source_kappa: Optional[float] = None,
    source_centers: Optional[jnp.ndarray] = None,
) -> Callable[[jnp.ndarray], jnp.ndarray]:
    """sphere source 分布に対応する log p0(x) を返す."""
    if source_distribution in (None, "uniform"):
        return lambda x: jnp.full(
            (x.shape[0],),
            -_log_sphere_area(x.shape[-1]),
            dtype=x.dtype,
        )

    if source_distribution != "vmf_mixture":
        raise ValueError(
            f"Unsupported sphere source_distribution={source_distribution!r}. "
            "Expected 'uniform' or 'vmf_mixture'."
        )

    if source_kappa is None:
        raise ValueError("source_kappa is required when source_distribution='vmf_mixture'")
    if source_centers is None:
        raise ValueError("source_centers is required when source_distribution='vmf_mixture'")
    centers = jnp.asarray(source_centers, dtype=jnp.float32)
    if centers.ndim != 2:
        raise ValueError(f"sphere source centers must have shape (K, D), got {centers.shape}")

    dim = int(centers.shape[-1])
    log_c = _log_vmf_normalizer(dim, float(source_kappa))
    log_num_components = jnp.log(jnp.asarray(centers.shape[0], dtype=centers.dtype))
    kappa = jnp.asarray(float(source_kappa), dtype=centers.dtype)
    log_c = jnp.asarray(log_c, dtype=centers.dtype)

    def base_logprob_fn(x: jnp.ndarray) -> jnp.ndarray:
        logits = log_c + kappa * (x @ centers.T)
        return jax.scipy.special.logsumexp(logits, axis=-1) - log_num_components

    return base_logprob_fn


def _compute_nll_simple_manifold(
    velocity_fn,
    params,
    samples: jnp.ndarray,
    key: jax.Array,
    *,
    base_logprob_fn,
    projx_fn,
    integ_error_fn=None,
    atol: float,
    rtol: float,
    num_steps: int,
    div_mode: str,
    max_steps: int = 1_000_000,
) -> dict:
    """Simple-manifold NLL with adaptive augmented-state integration.

    Note on `max_steps` (root cause of the D=1024 NaN failure mode):
    the adaptive dopri5 backward solve traverses [1, 0] and the PID controller
    floors the step size at `dtmin=1e-5` (diffrax `force_dtmin=True`, so the
    floor clips rather than raises). A stiff high-dimensional learned field can
    sit near that floor, which needs ~1e5 *accepted* steps just to cross the
    interval — leaving zero headroom for *rejected* attempts (diffrax counts
    accepted + rejected against `max_steps`). The previous cap of 1e5 was the
    same order as that floor, so a stiff D=1024 field could exhaust it and
    return NaN, which then makes `best_checkpoint_metric=nll_mean` unselectable.
    Raising the cap to 1e6 gives the controller real headroom WITHOUT changing
    the numerical method, tolerances, or any result for low-D / mesh runs (they
    finish far below the cap, so the trajectory and value are identical). It only
    changes behavior in the exact case the cap would otherwise force a NaN. The
    `except` below stays as a diagnostic for a genuinely divergent field; the
    point of this cap is that a well-trained field never reaches it.

    This helper implements the evaluation regime described in Chen & Lipman 2023
    for simple manifolds:

    - hypersphere: `dopri5`, atol=rtol=1e-7
    - high-dimensional flat torus: `dopri5`, atol=rtol=1e-5

    The paper reserves "projection after every step" for discrete mesh
    geometries instead; the reference repo mirrors that split via the
    `eval_projx` branch in `manifm/model_pl.py`.

    References:
    - Paper:
      `docs/arxiv_downloaded_tex/chen,flow_matching_on_general_geometries/main.tex`
      lines 1141-1169, 1194-1199
    - Reference repo:
      `docs/repository/Flow_Matching_on_General_Geometries/manifm/model_pl.py`
      lines 497-533
    """
    n_samples, ambient_dim = samples.shape

    if div_mode == "rademacher":
        v_rand = jax.random.randint(
            key, (n_samples, ambient_dim), 0, 2
        ).astype(samples.dtype) * 2 - 1
    else:
        v_rand = jnp.zeros((n_samples, ambient_dim), dtype=samples.dtype)

    # Backward likelihood solve on the augmented state [x, logdetjac].
    y1 = jnp.concatenate(
        [samples, jnp.zeros((n_samples, 1), dtype=samples.dtype)], axis=-1
    )
    dt0 = -1.0 / max(1, num_steps)

    def augmented_vecfield(t, y, ode_args):
        params_arg, v_rand_arg = ode_args
        x = y[..., :ambient_dim]
        vecfield_t = lambda x_: velocity_fn(params_arg, t, x_)
        dx, div = _output_and_div(vecfield_t, x, v=v_rand_arg, div_mode=div_mode)
        return jnp.concatenate([dx, div[..., None]], axis=-1)

    try:
        y0 = solve_ode(
            augmented_vecfield,
            y1,
            args=(params, v_rand),
            t0=1.0,
            t1=0.0,
            dt0=dt0,
            solver_type="dopri5",
            rtol=rtol,
            atol=atol,
            max_steps=max_steps,
        )
    except RuntimeError as exc:
        if not _is_expected_simple_manifold_solver_failure(exc):
            raise
        # High-dimensional manifold evaluation can hit the adaptive solver's
        # step budget for stiff learned fields. We surface that as a structured
        # diagnostic instead of crashing the whole training loop, because W2 is
        # still meaningful and early stopping is based on W2 only.
        failure_reason = f"{type(exc).__name__}: {str(exc).splitlines()[0]}"
        nan_array = jnp.full((n_samples,), jnp.nan, dtype=samples.dtype)
        return {
            "nll_mean": float("nan"),
            "nll_std": float("nan"),
            "nll_all": nan_array,
            "integ_error": float("nan"),
            "nll_failed": True,
            "nll_error": failure_reason,
        }

    x0_raw = y0[..., :ambient_dim]
    x0 = projx_fn(x0_raw)
    logdetjac = y0[..., -1]

    # Chen-Lipman reference repo projects once after adaptive integration and
    # logs the residual drift instead of projecting after every step.
    #
    # For sphere, Euclidean distance to the normalized point is a good drift
    # proxy. For torus, however, canonicalization by modulo 2π can move the
    # representative by exact multiples of 2π without any manifold drift at all.
    # Therefore the caller may supply a manifold-aware error function.
    if integ_error_fn is None:
        integ_error = float(jnp.max(jnp.linalg.norm(x0_raw - x0, axis=-1)))
    else:
        integ_error = float(integ_error_fn(x0_raw, x0))

    logp0 = base_logprob_fn(x0)
    logp1 = logp0 + logdetjac
    nll_all = -logp1

    return {
        "nll_mean": float(jnp.mean(nll_all)),
        "nll_std": float(jnp.std(nll_all)),
        "nll_all": nll_all,
        **_robust_nll_stats(nll_all),
        "integ_error": integ_error,
        "nll_failed": False,
        "nll_error": None,
    }


def compute_nll_sphere_fmogg(
    velocity_fn,
    params,
    samples: jnp.ndarray,
    key: jax.Array,
    num_steps: int = 1000,
    div_mode: str = "exact",
    *,
    source_distribution: str = "uniform",
    source_kappa: Optional[float] = None,
    source_centers: Optional[jnp.ndarray] = None,
) -> dict:
    """S^{d-1} NLL計算（Chen-Lipman hypersphere evaluation aligned）.

    Chen & Lipman 2023 state that hypersphere NLL is evaluated with adaptive
    `dopri5` and tolerance `1e-7`, while projection-after-every-step belongs to
    the mesh setting. We therefore keep the embedded FMOGG vector field but use
    the simple-manifold evaluation path:

    - ambient divergence (paper main.tex lines 1166-1169)
    - adaptive backward solve of the augmented state
    - one final projection only to quantify integration drift

    References:
    - Paper:
      `docs/arxiv_downloaded_tex/chen,flow_matching_on_general_geometries/main.tex`
      lines 1141-1169, 1194-1199
    - Reference repo:
      `docs/repository/Flow_Matching_on_General_Geometries/manifm/model_pl.py`
      lines 497-533

    p_0 = source_distribution に依存。
    既定値は球面一様 `1/|S^{d-1}|`。

    Args:
        velocity_fn: 速度場 (params, t, x) -> v, x は (N, D)
        params: モデルパラメータ
        samples: S^{d-1}上のターゲット点 (N, D)
        key: JAX PRNGキー
        num_steps: 初期ステップ幅ヒント用の分割数
        div_mode: "exact" or "rademacher"
        source_distribution: source 分布名。"uniform" または "vmf_mixture"
        source_kappa: vMF source の集中度
        source_centers: 生成分布が既知のときの mixture centers

    Returns:
        {"nll_mean": float, "nll_std": float, "nll_all": (N,), "integ_error": float}
    """
    from core.manifolds.sphere import projx as sphere_projx
    base_logprob_fn = _make_sphere_base_logprob_fn(
        source_distribution=source_distribution,
        source_kappa=source_kappa,
        source_centers=source_centers,
    )

    return _compute_nll_simple_manifold(
        velocity_fn,
        params,
        samples,
        key,
        base_logprob_fn=base_logprob_fn,
        projx_fn=sphere_projx,
        integ_error_fn=None,
        atol=1e-7,
        rtol=1e-7,
        num_steps=num_steps,
        div_mode=div_mode,
    )


def compute_nll_sphere_intrinsic(
    velocity_fn,
    params,
    samples: jnp.ndarray,
    key: jax.Array,
    num_steps: int = 1000,
    div_mode: str = "exact",
) -> dict:
    """S^2 NLL計算（補助的な intrinsic-chart 近似）.

    単一の球面座標 chart `(theta, phi)` 上で augmented ODE
    `d/dt [z, logp] = [v(z), -div_intrinsic(v)]` を解く補助実装。
    volume form は `sqrt(det(g)) = sin(theta)`。

    特異点処理:
    `theta=0` と `theta=pi` では `sin(theta)=0` になるため、現在の実装では
    `theta` をクリップして近似的に扱う。真の 2-chart atlas を実装しているわけではない。

    NOTE:
        これは S^2 の単一球面座標 chart を極近傍でクリップして使う近似実装であり、
        docstring 冒頭の説明ほど厳密な 2-chart atlas 実装ではない。active な評価
        経路は `compute_nll_sphere_fmogg()` であり、本関数は検証用の補助実装として
        扱うべきである。

    Args:
        velocity_fn: 速度場 (params, t, x) -> v, x は R^3 の (N, 3)
        params: モデルパラメータ
        samples: S^2上のターゲット点 (N, 3) in R^3
        key: JAX PRNGキー
        num_steps: Eulerステップ数
        div_mode: "exact" or "rademacher"

    Returns:
        {"nll_mean": float, "nll_std": float, "nll_all": (N,)}
    """
    N = samples.shape[0]

    # R^3 -> (theta, phi) 変換
    def r3_to_spherical(x):
        """(N, 3) -> (N, 2): (theta, phi)."""
        r = jnp.linalg.norm(x, axis=-1, keepdims=True)
        x_n = x / jnp.maximum(r, 1e-15)
        theta = jnp.arccos(jnp.clip(x_n[..., 2], -1.0, 1.0))
        phi = jnp.arctan2(x_n[..., 1], x_n[..., 0])
        phi = phi % (2 * jnp.pi)
        return jnp.stack([theta, phi], axis=-1)

    def spherical_to_r3(tp):
        """(N, 2) -> (N, 3): (theta, phi) -> (x, y, z)."""
        theta, phi = tp[..., 0], tp[..., 1]
        x = jnp.sin(theta) * jnp.cos(phi)
        y = jnp.sin(theta) * jnp.sin(phi)
        z = jnp.cos(theta)
        return jnp.stack([x, y, z], axis=-1)

    def velocity_in_chart(params, t, tp):
        """R^3速度場をchart座標(theta, phi)に変換.

        v_R3 = velocity_fn(params, t, x_R3) を (v_theta, v_phi) に変換。
        dx/dtheta = (cos(theta)cos(phi), cos(theta)sin(phi), -sin(theta))
        dx/dphi = (-sin(theta)sin(phi), sin(theta)cos(phi), 0)
        """
        x_r3 = spherical_to_r3(tp)
        v_r3 = velocity_fn(params, t, x_r3)

        theta, phi = tp[..., 0], tp[..., 1]
        sin_t = jnp.sin(theta)
        cos_t = jnp.cos(theta)
        sin_p = jnp.sin(phi)
        cos_p = jnp.cos(phi)

        # 基底ベクトル e_theta, e_phi
        e_theta_x = cos_t * cos_p
        e_theta_y = cos_t * sin_p
        e_theta_z = -sin_t

        e_phi_x = -sin_p
        e_phi_y = cos_p

        # v_theta = v . e_theta
        v_theta = v_r3[..., 0] * e_theta_x + v_r3[..., 1] * e_theta_y + v_r3[..., 2] * e_theta_z
        # v_phi = v . e_phi / sin(theta) (phi座標速度)
        safe_sin = jnp.maximum(sin_t, 1e-10)
        v_phi = (v_r3[..., 0] * e_phi_x + v_r3[..., 1] * e_phi_y) / safe_sin

        return jnp.stack([v_theta, v_phi], axis=-1)

    def intrinsic_div(params, t, tp):
        """Intrinsic divergence on S^2.

        div_S2(v) = (1/sin(theta)) * d/d(theta)[sin(theta)*v_theta] + (1/sin(theta)) * d/d(phi)[v_phi]

        exact mode: ヤコビアンから計算。
        """
        def vecfield_chart(tp_):
            return velocity_in_chart(params, t, tp_)

        if div_mode == "exact":
            def single_div(tpi):
                """単点のintrinsic divergence."""
                theta_i = tpi[0]
                sin_t = jnp.maximum(jnp.sin(theta_i), 1e-10)

                # f(theta, phi) = (sin(theta)*v_theta, v_phi) のヤコビアン
                def f_for_div(tp_single):
                    v_chart = velocity_in_chart(params, t, tp_single[None, :])[0]
                    sin_th = jnp.maximum(jnp.sin(tp_single[0]), 1e-10)
                    return jnp.array([sin_th * v_chart[0], v_chart[1]])

                J = jax.jacobian(f_for_div)(tpi)
                # div = (1/sin_t) * (dF0/d_theta + dF1/d_phi)
                return (J[0, 0] + J[1, 1]) / sin_t

            return jax.vmap(single_div)(tp)
        else:
            # Rademacher Hutchinson estimator in chart coordinates
            v_rand = jax.random.randint(key, (N, 2), 0, 2).astype(tp.dtype) * 2 - 1

            def vecfield_with_metric(tp_batch):
                """metric-weighted velocity for Hutchinson: (sin(theta)*v_theta, v_phi)."""
                v_chart = vecfield_chart(tp_batch)
                sin_t = jnp.maximum(jnp.sin(tp_batch[..., 0]), 1e-10)
                return jnp.stack([sin_t * v_chart[..., 0], v_chart[..., 1]], axis=-1)

            _, vjpfunc = jax.vjp(vecfield_with_metric, tp)
            vJ = vjpfunc(v_rand)[0]
            sin_t = jnp.maximum(jnp.sin(tp[..., 0]), 1e-10)
            return jnp.sum(vJ * v_rand, axis=-1) / sin_t

    # R^3 -> chart座標
    tp = r3_to_spherical(samples)

    # 拡張状態: [theta, phi, logdetjac]
    y = jnp.concatenate([tp, jnp.zeros((N, 1))], axis=-1)
    ts = jnp.linspace(1.0, 0.0, num_steps + 1)

    def euler_step(y, t_idx):
        t = ts[t_idx]
        dt = ts[t_idx + 1] - t
        tp_curr = y[..., :2]

        v_chart = velocity_in_chart(params, t, tp_curr)
        div = intrinsic_div(params, t, tp_curr)

        dy = jnp.concatenate([v_chart, div[..., None]], axis=-1)
        y_new = y + dt * dy

        # theta を [0, pi] にクリップ、phi を [0, 2*pi) に周期化
        theta_new = jnp.clip(y_new[..., 0], 1e-6, jnp.pi - 1e-6)
        phi_new = y_new[..., 1] % (2 * jnp.pi)
        y_new = jnp.stack([theta_new, phi_new, y_new[..., 2]], axis=-1)

        return y_new, None

    y_final, _ = jax.lax.scan(euler_step, y, jnp.arange(num_steps))

    logdetjac = y_final[..., -1]
    log_p0 = -jnp.log(4.0 * jnp.pi)
    logp1 = log_p0 + logdetjac
    nll_all = -logp1

    return {
        "nll_mean": float(jnp.mean(nll_all)),
        "nll_std": float(jnp.std(nll_all)),
        "nll_all": nll_all,
    }


# =============================================================================
# T^d NLL計算
# =============================================================================


def _make_torus_base_logprob_fn(
    *,
    dim: int,
    source_distribution: str = "uniform",
    source_kappa: Optional[float] = None,
    source_centers: Optional[jnp.ndarray] = None,
    source_factor_loadings: Optional[jnp.ndarray] = None,
    source_noise_scale: Optional[float] = None,
) -> Callable[[jnp.ndarray], jnp.ndarray]:
    """既知の torus source 分布に対応する log p0(x) を返す.

    サポート:
    - uniform
    - product_von_mises_mixture
    - low_rank_wrapped_gaussian_mixture (nearest-image approximation)
    """
    if source_distribution in (None, "uniform"):
        uniform_logprob = -dim * jnp.log(2.0 * jnp.pi)
        return lambda x: jnp.full((x.shape[0],), uniform_logprob, dtype=x.dtype)

    if source_distribution == "product_von_mises_mixture":
        if source_kappa is None:
            raise ValueError(
                "source_kappa is required when source_distribution='product_von_mises_mixture'"
            )
        if source_centers is None:
            raise ValueError(
                "source_centers is required when source_distribution='product_von_mises_mixture'"
            )

        centers = jnp.asarray(source_centers)
        if centers.ndim != 2 or centers.shape[-1] != dim:
            raise ValueError(f"source_centers must have shape (K, {dim}), got {centers.shape}")

        kappa = jnp.asarray(float(source_kappa), dtype=centers.dtype)
        log_component_norm = dim * (jnp.log(2.0 * jnp.pi) + jnp.log(jnp.i0(kappa)))
        log_num_components = jnp.log(float(centers.shape[0]))

        def _logprob(x: jnp.ndarray) -> jnp.ndarray:
            diff = x[:, None, :] - centers[None, :, :]
            log_components = kappa * jnp.sum(jnp.cos(diff), axis=-1) - log_component_norm
            return jax.nn.logsumexp(log_components, axis=1) - log_num_components

        return _logprob

    if source_distribution == "low_rank_wrapped_gaussian_mixture":
        if source_centers is None:
            raise ValueError(
                "source_centers is required when "
                "source_distribution='low_rank_wrapped_gaussian_mixture'"
            )
        if source_factor_loadings is None:
            raise ValueError(
                "source_factor_loadings is required when "
                "source_distribution='low_rank_wrapped_gaussian_mixture'"
            )
        if source_noise_scale is None:
            raise ValueError(
                "source_noise_scale is required when "
                "source_distribution='low_rank_wrapped_gaussian_mixture'"
            )

        centers = jnp.asarray(source_centers)
        factor_loadings = jnp.asarray(source_factor_loadings)
        if centers.ndim != 2 or centers.shape[-1] != dim:
            raise ValueError(f"source_centers must have shape (K, {dim}), got {centers.shape}")
        if factor_loadings.ndim != 3 or factor_loadings.shape[:2] != centers.shape:
            raise ValueError(
                "source_factor_loadings must have shape (K, d, r) matching source_centers; "
                f"got {factor_loadings.shape} vs centers {centers.shape}"
            )

        sigma = float(source_noise_scale)
        if sigma <= 0.0:
            raise ValueError("source_noise_scale must be positive")
        sigma2 = jnp.asarray(sigma * sigma, dtype=centers.dtype)
        d = jnp.asarray(float(dim), dtype=centers.dtype)
        eye_r = jnp.broadcast_to(
            jnp.eye(factor_loadings.shape[-1], dtype=centers.dtype),
            (factor_loadings.shape[0], factor_loadings.shape[-1], factor_loadings.shape[-1]),
        )
        gram = jnp.einsum("kdr,kds->krs", factor_loadings, factor_loadings) / sigma2
        system = eye_r + gram
        sign, logdet_small = jnp.linalg.slogdet(system)
        if not jnp.all(sign > 0):
            raise ValueError("low_rank_wrapped_gaussian_mixture covariance must be positive definite")
        system_inv = jnp.linalg.inv(system)
        logdet = d * jnp.log(sigma2) + logdet_small
        log_norm = 0.5 * (d * jnp.log(2.0 * jnp.pi) + logdet)
        log_num_components = jnp.log(float(centers.shape[0]))

        def _logprob(x: jnp.ndarray) -> jnp.ndarray:
            delta = ((x[:, None, :] - centers[None, :, :] + jnp.pi) % (2.0 * jnp.pi)) - jnp.pi
            proj = jnp.einsum("nkd,kdr->nkr", delta, factor_loadings)
            base_quad = jnp.sum(delta * delta, axis=-1) / sigma2
            correction = jnp.einsum("nkr,krs,nks->nk", proj, system_inv, proj) / (sigma2 * sigma2)
            quad = base_quad - correction
            log_components = -0.5 * quad - log_norm[None, :]
            return jax.nn.logsumexp(log_components, axis=1) - log_num_components

        return _logprob

    raise ValueError(
        f"Unsupported torus source_distribution={source_distribution!r}. "
        "Currently supported: 'uniform', 'product_von_mises_mixture', "
        "'low_rank_wrapped_gaussian_mixture'."
    )


def compute_nll_torus(
    velocity_fn,
    params,
    samples: jnp.ndarray,
    key: jax.Array,
    dim: int = 2,
    num_steps: int = 1000,
    div_mode: str = "rademacher",
    *,
    source_distribution: str = "uniform",
    source_kappa: Optional[float] = None,
    source_centers: Optional[jnp.ndarray] = None,
    source_factor_loadings: Optional[jnp.ndarray] = None,
    source_noise_scale: Optional[float] = None,
) -> dict:
    """T^d NLL計算（Chen-Lipman high-dimensional flat torus aligned）.

    The flat torus is a simple manifold with closed-form geodesics, so Chen &
    Lipman 2023 keep it on the adaptive-solver path and use `dopri5` with
    tolerance `1e-5`. Projection-after-every-step is again the mesh-only path.

    References:
    - Paper:
      `docs/arxiv_downloaded_tex/chen,flow_matching_on_general_geometries/main.tex`
      lines 357-360, 1099-1103, 1195-1199
    - Reference repo:
      `docs/repository/Flow_Matching_on_General_Geometries/manifm/model_pl.py`
      lines 497-533
      `docs/repository/Flow_Matching_on_General_Geometries/manifm/manifolds/torus.py`
      lines 13-34

    p_0 = source_distribution に依存。

    Args:
        velocity_fn: 速度場 (params, t, x) -> v, x は (N, d)
        params: モデルパラメータ
        samples: T^d上のターゲット点 (N, d), 値域 [0, 2*pi)
        key: JAX PRNGキー
        dim: トーラスの次元
        num_steps: 初期ステップ幅ヒント用の分割数
        div_mode: "exact" or "rademacher". High-dimensional torus evaluation
            defaults to "rademacher" because it is substantially cheaper while
            remaining stable in practice.
        source_distribution: source 分布名。"uniform" または
            "product_von_mises_mixture" または
            "low_rank_wrapped_gaussian_mixture"。
        source_kappa: product-von-Mises mixture source の集中度。
        source_centers: source mixture centers, shape (K, d)。
        source_factor_loadings: low-rank wrapped Gaussian source の factor loading。
        source_noise_scale: low-rank wrapped Gaussian source の isotropic noise。

    Returns:
        {"nll_mean": float, "nll_std": float, "nll_all": (N,), "integ_error": float}
    """
    from core.manifolds.flat_torus import projx as torus_projx, log_map as torus_log_map

    _, ambient_dim = samples.shape
    assert ambient_dim == dim, f"Expected dim={dim}, got {ambient_dim}"
    if source_distribution not in (
        None,
        "uniform",
        "product_von_mises_mixture",
        "low_rank_wrapped_gaussian_mixture",
    ):
        logger.warning(
            "Torus NLL source_distribution=%s is not implemented; returning NaN.",
            source_distribution,
        )
        nll_all = jnp.full((samples.shape[0],), jnp.nan, dtype=samples.dtype)
        return {
            "nll_mean": float("nan"),
            "nll_std": float("nan"),
            "nll_all": nll_all,
            "integ_error": float("nan"),
        }

    base_logprob_fn = _make_torus_base_logprob_fn(
        dim=dim,
        source_distribution=source_distribution,
        source_kappa=source_kappa,
        source_centers=source_centers,
        source_factor_loadings=source_factor_loadings,
        source_noise_scale=source_noise_scale,
    )

    return _compute_nll_simple_manifold(
        velocity_fn,
        params,
        samples,
        key,
        base_logprob_fn=base_logprob_fn,
        projx_fn=torus_projx,
        integ_error_fn=lambda x_raw, x_proj: jnp.max(
            jnp.linalg.norm(torus_log_map(x_proj, x_raw), axis=-1)
        ),
        atol=1e-5,
        rtol=1e-5,
        num_steps=num_steps,
        div_mode=div_mode,
    )
