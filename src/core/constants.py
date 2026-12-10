"""プロジェクト全体の定数

core/ および strategies/ で使用される閾値・数値安定化定数。
"""

# --- geodesics.py用 ---
SPECTRAL_DISTANCE_EPS = 1e-10      # sqrt(dist_sq + EPS) での数値安定化
GRADIENT_NORM_EPS = 1e-10          # 勾配ノルム計算 grad_norm_sq + EPS
VELOCITY_GRAD_EPS = 1e-20          # fmogg_velocity_field用（より厳密な閾値）
DEFAULT_INITIAL_DT = 0.01          # ODE初期ステップサイズ
DIFFUSION_TIME_TAU = 1.0           # スペクトル距離計算のデフォルト拡散時間
TIME_EPS = 1e-5                    # ODE積分のt=0回避用閾値

# --- projection.py用 ---
EDGE_LENGTH_THRESHOLD = 1e-10      # 辺長ゼロ判定閾値
NORMAL_NORM_EPS = 1e-10            # 法線ベクトル正規化のEPS
BARYCENTRIC_DENOM_EPS = 1e-10      # 重心座標計算の分母EPS
INVALID_FACE_DISTANCE = 1e10       # 無効フェースの距離ペナルティ

# --- mesh_preprocessing.py用 ---
MESH_NORM_EPS = 1e-15             # メッシュノルム計算EPS（API互換性のため維持）
MASS_FLOOR = 1e-15                # 質量行列の下限値
LAPLACIAN_ZERO_THRESHOLD = 1e-8   # Laplacian固有値ゼロ判定
EIGSH_MAX_ITER = 100000           # FMOGG準拠: scipy.sparse.linalg.eigsh反復上限

# --- spectral_weights.py用 ---
EIGENVALUE_ZERO_THRESHOLD = 1e-8  # 固有値ゼロ判定閾値
# --- shared_spectral.py用 ---
EIGENVALUE_FLOOR = 1e-8           # 固有値フロア（ゼロ除算防止）

# --- shared_matching.py用 ---
ZERO_ROW_THRESHOLD = 1e-10        # 輸送行列の行和ゼロ判定
SCORE_COMPARISON_TOLERANCE = 1e-10  # スコア比較許容差
LOG_PROB_EPSILON = 1e-10          # 対数確率の数値安定化

# --- ot_spec_dist.py用 ---
DEFAULT_SINKHORN_THRESHOLD = 1e-3  # Sinkhorn収束閾値デフォルト（OTT-JAX標準）
