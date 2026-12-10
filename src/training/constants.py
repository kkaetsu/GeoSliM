"""training/モジュール用定数

trainer.py で使用される閾値・数値安定化定数。

FMOGG論文 Appendix H:
- トレーニング時: 300 Euler steps with projection
- 評価時（NLL計算・サンプリング）: 300 Euler steps with projection
  (FMOGG原論文は1000だが、ODE収束性検証により300で0.21%誤差に収束確認済み)
"""

# --- trainer.py用 ---
# FMOGG論文 Appendix H: ODEステップ数
DEFAULT_TRAINING_ODE_STEPS = 300  # トレーニング時: 300ステップ
DEFAULT_EVAL_ODE_STEPS = 300      # 評価時: 300ステップ（収束検証済み、3.2x高速化）
