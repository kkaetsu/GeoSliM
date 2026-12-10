"""FMOGG (Flow Matching on General Geometries) Model

論文: Flow Matching on General Geometries (Chen & Lipman, ICLR 2024)
Repository: https://github.com/facebookresearch/riemannian-fm

アーキテクチャ: Unbatch(ProjectToTangent(tMLP(...), manifold))

主要モジュール:
- ConcatLinear: 時間依存バイアス (W*x + V*t)
- TimeDependentSwish: 時間適応型Swish活性化
- ProjectToTangent: 接空間射影 (projx -> vecfield -> proju)
- Unbatch: 単一/バッチ入力の統一ラッパー
"""

import jax
import jax.numpy as jnp
from flax import linen as nn
from typing import Optional

from models.constants import SWISH_BETA_DIM_MAX


def encode_torus_features(x: jnp.ndarray, fourier: Optional[int]) -> jnp.ndarray:
    """FMOGG PositionalEncoding (arch.py L42-56).

    FMOGG順序: [sin(1x),...,sin(nx)] ++ [cos(1x),...,cos(nx)]

    Args:
        x: 入力 (..., d), [0, 2π)上の角度
        fourier: Fourier特徴数。Noneならエンコーディングなし

    Returns:
        fourier=None: x そのまま (..., d)
        fourier=n: [sin(1x),...,sin(nx),cos(1x),...,cos(nx)] (..., 2*n*d)
    """
    if fourier is None:
        return x
    sin_features = [jnp.sin((i + 1) * x) for i in range(fourier)]
    cos_features = [jnp.cos((i + 1) * x) for i in range(fourier)]
    return jnp.concatenate(sin_features + cos_features, axis=-1)


def _prepare_time_input(t: jnp.ndarray, batch_size: int) -> jnp.ndarray:
    """時刻入力を (batch_size, 1) 形状に変換"""
    t_array = jnp.atleast_1d(t)
    if t_array.shape[0] == 1:
        return jnp.broadcast_to(t_array.reshape(1, 1), (batch_size, 1))
    return t_array.reshape(-1, 1)


class ConcatLinear(nn.Module):
    """時間依存バイアスを持つLinear層: output = W*x + b + V*t (V=0初期化)"""
    features: int
    use_spatial_bias: bool = True
    dtype: Optional[jnp.dtype] = None

    @nn.compact
    def __call__(self, t: jnp.ndarray, x: jnp.ndarray) -> jnp.ndarray:
        spatial = nn.Dense(
            self.features, use_bias=self.use_spatial_bias,
            dtype=self.dtype, param_dtype=jnp.float32, name="spatial",
        )(x)
        t_input = _prepare_time_input(t, x.shape[0])
        temporal = nn.Dense(
            self.features, use_bias=False, kernel_init=nn.initializers.zeros,
            dtype=self.dtype, param_dtype=jnp.float32, name="temporal",
        )(t_input)
        return spatial + temporal


class TimeDependentSwish(nn.Module):
    """時間適応型Swish: f(t, x) = x * sigmoid(x * beta(t))  (beta は2層MLP)"""
    d_model: int
    dtype: Optional[jnp.dtype] = None

    @nn.compact
    def __call__(self, t: jnp.ndarray, x: jnp.ndarray) -> jnp.ndarray:
        beta_dim = min(SWISH_BETA_DIM_MAX, self.d_model * 4)
        t_input = _prepare_time_input(t, x.shape[0])
        beta = nn.Dense(
            beta_dim, dtype=self.dtype, param_dtype=jnp.float32, name="beta_layer1",
        )(t_input)
        beta = nn.softplus(beta)
        beta = nn.Dense(
            self.d_model, dtype=self.dtype, param_dtype=jnp.float32, name="beta_layer2",
        )(beta)
        beta = nn.softplus(beta)
        return x * nn.sigmoid(x * beta)


class ProjectToTangent(nn.Module):
    """接空間射影レイヤー

    FMOGG準拠 (manifm/model/arch.py): projx -> vecfield -> proju

    manifold_type="mesh" かつ geom_dict 提供時のみ射影を適用。
    それ以外は vecfield のみ（射影なし）。
    """
    vecfield: nn.Module
    manifold_type: str = "sphere"

    @nn.compact
    def __call__(
        self,
        t: jnp.ndarray,
        x: jnp.ndarray,
        geom_dict: Optional[dict] = None
    ) -> jnp.ndarray:
        if self.manifold_type == "mesh" and geom_dict is not None:
            # 注: 訓練・評価パスでは外部でprojuを呼び出すため、このパスには到達しない
            # （face_idxキャッシュ最適化のため）。
            # プロファイリングスクリプト（scripts/profile_bottlenecks.py）からは到達する。
            from core.projection import projx, proju

            proj_result = projx(geom_dict, x)
            x_projected = proj_result['projected_points']
            v = self.vecfield(t, x_projected)
            return proju(geom_dict, x_projected, v)

        if self.manifold_type == "sphere":
            # Chen & Lipman 2023, Eq. (vector field parameterization):
            # v_t(x) = g(x)^(-1/2) P_{pi(x)} v_theta(t, pi(x))
            # Hypersphere has log|g| = 0, so the practical rule is
            # "projx -> vecfield -> proju". The reference repo applies this in
            # `manifm/model/arch.py` for all simple embedded manifolds.
            from core.manifolds.sphere import projx as sphere_projx, proju as sphere_proju
            x = sphere_projx(x)
            v = self.vecfield(t, x)
            return sphere_proju(x, v)

        if self.manifold_type == "torus":
            # Chen & Lipman 2023 treat the flat torus as a simple embedded
            # manifold and still use the same parameterization
            # "projx -> vecfield -> proju"; see main.tex lines 1125-1133 and the
            # reference repo `manifm/model/arch.py` lines 99-101.
            #
            # Even though proju is the identity on a flat torus, projx is still
            # important because the canonical coordinates live on [0, 2pi)^d.
            from core.manifolds.flat_torus import projx as torus_projx, proju as torus_proju

            x = torus_projx(x)
            v = self.vecfield(t, x)
            return torus_proju(x, v)

        # euclidean: 射影なし
        return self.vecfield(t, x)


class Unbatch(nn.Module):
    """バッチ処理ラッパー

    単一サンプル (dim,) とバッチ (batch_size, dim) の両方に対応。
    ODEソルバー（明示Euler法）との統合に必須。
    """
    vecfield: nn.Module

    @nn.compact
    def __call__(
        self,
        t: jnp.ndarray,
        x: jnp.ndarray,
        geom_dict: Optional[dict] = None
    ) -> jnp.ndarray:
        has_batch = x.ndim > 1

        if not has_batch:
            x = x.reshape(1, -1)

        if geom_dict is not None:
            v = self.vecfield(t, x, geom_dict=geom_dict)
        else:
            v = self.vecfield(t, x)

        if not has_batch:
            v = v[0]

        return v


class tMLP(nn.Module):
    """時間依存MLP: 入力層 -> (Swish + 隠れ層) x (num_layers-2) -> Swish -> 出力層

    manifold_type="torus" かつ fourier指定時、FMOGG PositionalEncodingを適用。
    fourier=None（デフォルト）: エンコーディングなし（FMOGG train.yaml準拠）
    """
    d_model: int
    num_layers: int
    input_dim: Optional[int] = None
    output_dim: Optional[int] = None
    dtype: Optional[jnp.dtype] = None
    manifold_type: str = "mesh"
    fourier: Optional[int] = None

    @nn.compact
    def __call__(self, t: jnp.ndarray, x: jnp.ndarray) -> jnp.ndarray:
        output_dim = self.output_dim or x.shape[-1]

        # torus: FMOGG PositionalEncoding（fourier指定時のみ）
        if self.manifold_type == "torus":
            x_in = encode_torus_features(x, self.fourier)
        else:
            x_in = x

        h = ConcatLinear(self.d_model, dtype=self.dtype, name="input_layer")(t, x_in)

        for i in range(self.num_layers - 2):
            h = TimeDependentSwish(self.d_model, dtype=self.dtype, name=f"swish_{i}")(t, h)
            h = ConcatLinear(self.d_model, dtype=self.dtype, name=f"hidden_{i}")(t, h)
        h = TimeDependentSwish(self.d_model, dtype=self.dtype, name="final_swish")(t, h)
        return ConcatLinear(output_dim, dtype=self.dtype, name="output_layer")(t, h)


class FMOGGModel(nn.Module):
    """Unbatch(ProjectToTangent(tMLP(...)))

    dtype: None=float32, bfloat16でA100 TensorCore活用
    use_remat: gradient checkpointing（メモリ削減、計算時間微増）
    fourier: FMOGG PositionalEncoding周波数数（torus用）。None=エンコーディングなし
    """
    d_model: int = 512
    num_layers: int = 4
    manifold_type: str = "sphere"
    dtype: Optional[jnp.dtype] = None
    use_remat: bool = False
    fourier: Optional[int] = None

    @nn.compact
    def __call__(
        self,
        t: jnp.ndarray,
        x: jnp.ndarray,
        geom_dict: Optional[dict] = None
    ) -> jnp.ndarray:
        MLPClass = nn.remat(tMLP) if self.use_remat else tMLP
        core_mlp = MLPClass(
            d_model=self.d_model,
            num_layers=self.num_layers,
            dtype=self.dtype,
            manifold_type=self.manifold_type,
            fourier=self.fourier,
            name="core_mlp"
        )
        proj_mlp = ProjectToTangent(
            vecfield=core_mlp,
            manifold_type=self.manifold_type,
            name="project_to_tangent"
        )
        model = Unbatch(vecfield=proj_mlp, name="unbatch")
        return model(t, x, geom_dict=geom_dict)
