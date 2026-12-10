"""訓練メトリクスをCSV/JSONに保存する

訓練結果をファイルに保存し、後続の可視化スクリプトで利用可能にする。
欠損値はnp.nanで統一（数値dtype維持のため）。
"""
import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd


def _json_default(obj):
    """JAX/NumPy配列をJSON互換のPython型に変換"""
    if hasattr(obj, 'tolist'):  # JAX/NumPy array（多次元・スカラー両対応）
        return obj.tolist()
    if hasattr(obj, 'item'):  # フォールバック: np.generic スカラー
        return obj.item()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


class MetricsLogger:
    """訓練メトリクスをファイルに保存するクラス"""

    def __init__(self, output_dir: Path):
        """
        Args:
            output_dir: 出力先ディレクトリ
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def save_evaluation_history(
        self,
        metrics: Dict[str, Any],
        strategy_name: str,
    ) -> Path:
        """評価履歴をCSVとして保存

        Args:
            metrics: trainer.train_loopの戻り値。以下のキーを含む:
                - loss_history: List[float] - 各データパスのロス
                - evaluation: List[Dict] - 評価結果（step, data_pass, nll_mean, w2_distance, ...)
                - time_records: Dict - 時間計測結果
                    - compile_time: float - 準備時間
                    - train_times: List[float] - 各データパスの訓練時間
                    - eval_times: Dict[int, float] - 評価時間（ステップ数がキー）
            strategy_name: 戦略名（ファイル名に使用）

        Returns:
            保存したCSVのパス
        """
        loss_history = metrics.get("loss_history", [])
        evaluation = metrics.get("evaluation", [])
        time_records = metrics.get("time_records", {})

        eval_times = time_records.get("eval_times", {})
        train_times = time_records.get("train_times", [])
        compile_time = time_records.get("compile_time", np.nan)

        # 全データパスの行を作成
        rows = []
        for data_pass_idx, loss in enumerate(loss_history):
            row = {
                "data_pass": data_pass_idx + 1,
                "loss": loss,
                "train_time": (
                    train_times[data_pass_idx]
                    if data_pass_idx < len(train_times)
                    else np.nan
                ),
                "compile_time": compile_time if data_pass_idx == 0 else np.nan,
            }
            rows.append(row)

        # 評価結果をdata_passで対応する行にマージ
        eval_by_data_pass = {
            e.get("data_pass"): e
            for e in evaluation
            if e.get("data_pass") is not None
        }
        for row in rows:
            dp = row["data_pass"]
            eval_data = eval_by_data_pass.get(dp, {})
            row["step"] = eval_data.get("step", np.nan)
            row["w2"] = eval_data.get("w2_distance", np.nan)
            row["nll"] = eval_data.get("nll_mean", np.nan)
            # Simple-manifold evaluation (sphere / torus) also reports the
            # post-solver manifold drift `integ_error`, mirroring the
            # Chen-Lipman reference repo's integration-error check after the
            # adaptive solve.
            row["integ_error"] = eval_data.get("integ_error", np.nan)
            row["nll_failed"] = eval_data.get("nll_failed", np.nan)
            row["nll_error"] = eval_data.get("nll_error", np.nan)
            step_key = eval_data.get("step")
            row["eval_time"] = eval_times.get(step_key, np.nan) if step_key is not None else np.nan

        df = pd.DataFrame(rows)
        csv_path = self.output_dir / f"evaluation_history_{strategy_name}.csv"
        df.to_csv(csv_path, index=False)
        return csv_path

    def save_experiment_result(
        self,
        result: Dict[str, Any],
    ) -> Path:
        """最終結果をJSONとして保存

        Args:
            result: 保存する結果データ

        Returns:
            保存したJSONのパス
        """
        json_path = self.output_dir / "experiment_result.json"
        with open(json_path, "w") as f:
            json.dump(result, f, indent=2, default=_json_default)
        return json_path
