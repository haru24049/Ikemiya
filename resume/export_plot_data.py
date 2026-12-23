"""ワークスペースの実測結果と共有されたGroupLens系結果を、グラフ・表作成用の数値ファイルへ出力する。

グラフ描画スクリプトはこのスクリプトが出力した CSV / JSON のみを読み込むため、
見た目の修正時に実験を再実行する必要がない。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"
DATA_OUT_DIR = Path(__file__).resolve().parent / "data"

# 1人目（テーマ1）から共有された GroupLens / k-Means+GroupLens の実測結果
GROUPLENS_SHARED = {
    "non_personalized_mean": {
        "method_id": "non_personalized_mean",
        "label_ja": "非パーソナライズ平均",
        "label_en": "Non-personalized mean",
        "condition": "K=1, p=0",
        "mae": 0.5163,
        "mae_sd": None,
        "roc_auc": 0.5397,
        "roc_auc_sd": None,
        "note": "観光地別全体平均",
    },
    "grouplens_all": {
        "method_id": "grouplens_all",
        "label_ja": "GroupLens（全員）",
        "label_en": "GroupLens (all)",
        "condition": "K=1",
        "mae": 0.4879,
        "mae_sd": None,
        "roc_auc": 0.7135,
        "roc_auc_sd": None,
        "note": "メモリベース基準",
    },
    "kmeans_grouplens_best_auc": {
        "method_id": "kmeans_grouplens_best_auc",
        "label_ja": "k-Means+GroupLens",
        "label_en": "k-Means+GroupLens (K=2)",
        "condition": "K=2 (AUC最良)",
        "mae": 0.4735,
        "mae_sd": 0.0101,
        "roc_auc": 0.7371,
        "roc_auc_sd": 0.0303,
        "note": "メモリベースAUC最良",
    },
    "kmeans_grouplens_best_mae": {
        "method_id": "kmeans_grouplens_best_mae",
        "label_ja": "k-Means+GroupLens",
        "label_en": "k-Means+GroupLens (K=8)",
        "condition": "K=8 (MAE最良)",
        "mae": 0.4619,
        "mae_sd": 0.0249,
        "roc_auc": 0.6884,
        "roc_auc_sd": 0.0498,
        "note": "メモリベースMAE最良",
    },
}


def main() -> None:
    DATA_OUT_DIR.mkdir(parents=True, exist_ok=True)

    pca_df = pd.read_csv(RESULTS_DIR / "pca_results.csv")
    sw_df = pd.read_csv(RESULTS_DIR / "switching_pca_results.csv")
    runs_df = pd.read_csv(RESULTS_DIR / "k_lines_runs.csv")
    pred_df = pd.read_csv(RESULTS_DIR / "test_predictions.csv")

    test_rows = pd.read_csv(
        BASE_DIR / "kinki_test.csv",
        encoding="cp932",
        header=None,
        skipfooter=1,
        engine="python",
    ).to_numpy(dtype=int)
    test_labels = (test_rows[:, 2] >= 4).astype(int)

    # 非パーソナライズ平均の一致を検証
    base_row = pca_df.loc[pca_df["components"] == 0].iloc[0]
    assert round(float(base_row["mae"]), 4) == GROUPLENS_SHARED["non_personalized_mean"]["mae"]
    assert round(float(base_row["roc_auc"]), 4) == GROUPLENS_SHARED["non_personalized_mean"]["roc_auc"]

    # スイープCSVを保存（描画スクリプトが直接読む独立ファイル）
    pca_df.to_csv(DATA_OUT_DIR / "pca_sweep.csv", index=False)
    sw_df.to_csv(DATA_OUT_DIR / "switching_pca_sweep.csv", index=False)

    # 主要手法比較テーブルの生成
    pca_nz = pca_df.loc[pca_df["components"] >= 1]
    pca_best = pca_nz.loc[pca_nz["roc_auc"].idxmax()]
    sw_best_mae = sw_df.loc[sw_df["mae"].idxmin()]
    sw_best_auc = sw_df.loc[sw_df["roc_auc"].idxmax()]
    sw_k2_best_auc = sw_df.loc[sw_df["clusters"] == 2].sort_values("roc_auc", ascending=False).iloc[0]

    method_rows = [
        GROUPLENS_SHARED["non_personalized_mean"],
        GROUPLENS_SHARED["grouplens_all"],
        GROUPLENS_SHARED["kmeans_grouplens_best_auc"],
        GROUPLENS_SHARED["kmeans_grouplens_best_mae"],
        {
            "method_id": "pca_best",
            "label_ja": "通常PCA",
            "label_en": f"PCA (p={int(pca_best['components'])})",
            "condition": f"K=1, p={int(pca_best['components'])}",
            "mae": float(pca_best["mae"]),
            "mae_sd": None,
            "roc_auc": float(pca_best["roc_auc"]),
            "roc_auc_sd": None,
            "note": "通常PCA最良 (MAE/AUC)",
        },
        {
            "method_id": "switching_pca_best_mae",
            "label_ja": "スイッチングPCA",
            "label_en": f"Switching PCA (K={int(sw_best_mae['clusters'])}, p={int(sw_best_mae['components'])})",
            "condition": f"K={int(sw_best_mae['clusters'])}, p={int(sw_best_mae['components'])} (MAE最良)",
            "mae": float(sw_best_mae["mae"]),
            "mae_sd": None,
            "roc_auc": float(sw_best_mae["roc_auc"]),
            "roc_auc_sd": None,
            "note": "全手法中MAE最小",
        },
        {
            "method_id": "switching_pca_best_auc",
            "label_ja": "スイッチングPCA",
            "label_en": f"Switching PCA (K={int(sw_best_auc['clusters'])}, p={int(sw_best_auc['components'])})",
            "condition": f"K={int(sw_best_auc['clusters'])}, p={int(sw_best_auc['components'])} (AUC最良)",
            "mae": float(sw_best_auc["mae"]),
            "mae_sd": None,
            "roc_auc": float(sw_best_auc["roc_auc"]),
            "roc_auc_sd": None,
            "note": "全手法中AUC最大",
        },
    ]
    pd.DataFrame(method_rows).to_csv(DATA_OUT_DIR / "method_comparison.csv", index=False)

    # ROC曲線座標の算出・保存（PCA_p0, PCA_p2, Switching_K4_p5）
    roc_records = []
    roc_summary = {}
    for model_name in ("PCA_p0", "PCA_p2", "Switching_K4_p5"):
        sub = pred_df.loc[pred_df["model"] == model_name].sort_values("test_index")
        scores = sub["score"].to_numpy(dtype=float)
        fpr, tpr, thresholds = roc_curve(test_labels, scores)
        auc_val = float(roc_auc_score(test_labels, scores))
        roc_summary[model_name] = auc_val
        for f, t, th in zip(fpr, tpr, thresholds):
            roc_records.append(
                {
                    "model": model_name,
                    "fpr": float(f),
                    "tpr": float(t),
                    "threshold": float(th) if np.isfinite(th) else None,
                    "roc_auc": auc_val,
                }
            )
    pd.DataFrame(roc_records).to_csv(DATA_OUT_DIR / "roc_curves.csv", index=False)

    # k-Lines サマリー
    klines_summary = []
    for k in (2, 3, 4, 5):
        sub = sw_df.loc[sw_df["clusters"] == k]
        sub_runs = runs_df.loc[runs_df["clusters"] == k]
        b_mae = sub.loc[sub["mae"].idxmin()]
        b_auc = sub.loc[sub["roc_auc"].idxmax()]
        klines_summary.append(
            {
                "K": k,
                "min_objective": float(sub["objective"].iloc[0]),
                "median_objective": float(sub_runs["objective"].median()),
                "converged_runs": int(sub_runs["converged"].sum()),
                "total_runs": int(len(sub_runs)),
                "selected_iterations": int(sub["iterations"].iloc[0]),
                "cluster_sizes": [int(x) for x in str(sub["cluster_sizes"].iloc[0]).split(";")],
                "best_mae": float(b_mae["mae"]),
                "best_mae_p": int(b_mae["components"]),
                "best_roc_auc": float(b_auc["roc_auc"]),
                "best_roc_auc_p": int(b_auc["components"]),
            }
        )

    payload = {
        "dataset": {
            "n_users": 70,
            "n_places": 21,
            "n_train_ones": 385,
            "n_train_zeros": 1085,
            "n_test": int(len(test_labels)),
            "n_test_pos": int((test_labels == 1).sum()),
            "n_test_neg": int((test_labels == 0).sum()),
            "const_one_mae": float((test_labels == 0).sum() / len(test_labels)),
        },
        "method_comparison": method_rows,
        "klines_summary": klines_summary,
        "switching_k2_best_auc": {
            "K": 2,
            "p": int(sw_k2_best_auc["components"]),
            "mae": float(sw_k2_best_auc["mae"]),
            "roc_auc": float(sw_k2_best_auc["roc_auc"]),
        },
        "roc_auc_check": roc_summary,
    }
    (DATA_OUT_DIR / "resume_experiment_data.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("Exported verified data to:", DATA_OUT_DIR)
    for p in sorted(DATA_OUT_DIR.iterdir()):
        print(f"  - {p.name} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
