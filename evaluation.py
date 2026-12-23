"""性能指標、結果表、比較グラフを作成する。"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MultipleLocator
from sklearn.metrics import mean_absolute_error, roc_auc_score, roc_curve


CLUSTER_COLORS = {
    1: "tab:blue",
    2: "tab:orange",
    3: "tab:green",
    4: "tab:red",
    5: "tab:purple",
}

# 発表レジュメ・資料掲載用の高解像度出力設定（DPI）。
GRAPH_DPI = 600


def score_predictions(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    """二値正解と連続スコアからMAEとROC-AUCを計算する。"""
    return {
        "mae": float(mean_absolute_error(labels, scores)),
        "roc_auc": float(roc_auc_score(labels, scores)),
    }


def save_results(
    output_dir: Path,
    pca_rows: list[dict],
    switching_rows: list[dict],
    run_rows: list[dict],
    prediction_rows: list[dict],
) -> None:
    """分析結果と各予測スコアをCSVで保存する。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(pca_rows).to_csv(output_dir / "pca_results.csv", index=False)
    pd.DataFrame(switching_rows).to_csv(
        output_dir / "switching_pca_results.csv", index=False
    )
    pd.DataFrame(run_rows).to_csv(output_dir / "k_lines_runs.csv", index=False)
    pd.DataFrame(prediction_rows).to_csv(
        output_dir / "test_predictions.csv", index=False
    )


def _plot_roc(
    axis: plt.Axes,
    labels: np.ndarray,
    scores: np.ndarray,
    label: str,
    linewidth: float = 1.5,
    color: str | None = None,
) -> float:
    """ROC曲線を1本描き、AUCを凡例に含める。"""
    fpr, tpr, _ = roc_curve(labels, scores)
    auc = roc_auc_score(labels, scores)
    axis.plot(
        fpr,
        tpr,
        linewidth=linewidth,
        color=color,
        label=f"{label} (AUC={auc:.3f})",
    )
    return auc


def _finish_roc(axis: plt.Axes, title: str) -> None:
    """ROC曲線用の共通設定を適用する。"""
    axis.plot([0, 1], [0, 1], linestyle="--", color="gray")
    axis.set(
        title=title,
        xlabel="False positive rate",
        ylabel="True positive rate",
    )
    axis.grid(True, alpha=0.3)


def _format_component_axis(axis: plt.Axes) -> None:
    """主成分数の横軸を、全グラフで0〜21・2.0刻みに揃える（p=0の点が見切れない余白付き）。"""
    axis.set_xlim(-0.5, 21)
    axis.xaxis.set_major_locator(MultipleLocator(2))


def _plot_baseline(axis: plt.Axes, value: float) -> None:
    """パーソナライズなし平均予測（p=0）の基準線を破線で描く。"""
    axis.axhline(
        value,
        linestyle="--",
        color="gray",
        linewidth=1.2,
        label=f"Non-personalized mean (p=0: {value:.3f})",
    )


def save_graphs(
    output_dir: Path,
    pca_rows: list[dict],
    switching_rows: list[dict],
    prediction_sets: dict[str, tuple[np.ndarray, np.ndarray]],
) -> None:
    """比較図と、通常PCA・スイッチングPCA単体の図を保存する。"""
    graph_dir = output_dir / "graphs"
    graph_dir.mkdir(parents=True, exist_ok=True)
    pca_frame = pd.DataFrame(pca_rows)
    switching_frame = pd.DataFrame(switching_rows)
    baseline_rows = pca_frame[pca_frame["components"] == 0]
    baseline_values = (
        {
            "mae": float(baseline_rows["mae"].iloc[0]),
            "roc_auc": float(baseline_rows["roc_auc"].iloc[0]),
        }
        if not baseline_rows.empty
        else {}
    )

    # --- 通常PCAとスイッチングPCAの比較 ---
    for metric, ylabel, title, filename in [
        ("mae", "MAE", "MAE by component count", "mae_comparison.png"),
        ("roc_auc", "ROC-AUC", "ROC-AUC by component count", "roc_auc_comparison.png"),
    ]:
        fig, axis = plt.subplots(figsize=(8, 5))
        if metric in baseline_values:
            _plot_baseline(axis, baseline_values[metric])
        axis.plot(
            pca_frame["components"],
            pca_frame[metric],
            marker="o",
            color=CLUSTER_COLORS[1],
            label="PCA (K=1)",
        )
        for cluster_count, group in switching_frame.groupby("clusters"):
            axis.plot(
                group["components"],
                group[metric],
                marker="o",
                color=CLUSTER_COLORS[int(cluster_count)],
                label=f"Switching PCA (K={cluster_count})",
            )
        axis.set(title=title, xlabel="Component count", ylabel=ylabel)
        _format_component_axis(axis)
        axis.grid(True, alpha=0.3)
        axis.legend()
        fig.tight_layout()
        fig.savefig(graph_dir / filename, dpi=GRAPH_DPI)
        plt.close(fig)

    # 比較用ROC曲線は、通常PCA（p>=1）とスイッチングPCAのAUC最良モデル同士を描く。
    pca_nonzero_rows = [row for row in pca_rows if row["components"] >= 1]
    pca_best_auc = max(pca_nonzero_rows or pca_rows, key=lambda row: row["roc_auc"])
    switch_best_auc = max(switching_rows, key=lambda row: row["roc_auc"])
    fig, axis = plt.subplots(figsize=(8, 5))
    for row, color in (
        (pca_best_auc, CLUSTER_COLORS[1]),
        (switch_best_auc, CLUSTER_COLORS[int(switch_best_auc["clusters"])]),
    ):
        labels, scores = prediction_sets[row["model"]]
        _plot_roc(axis, labels, scores, row["model"], color=color)
    _finish_roc(axis, "ROC curves: best AUC models")
    axis.legend()
    fig.tight_layout()
    fig.savefig(graph_dir / "roc_curves.png", dpi=GRAPH_DPI)
    plt.close(fig)

    # --- 通常PCA単体 ---
    fig, axis = plt.subplots(figsize=(8, 5))
    if "mae" in baseline_values:
        _plot_baseline(axis, baseline_values["mae"])
    axis.plot(
        pca_frame["components"],
        pca_frame["mae"],
        marker="o",
        color=CLUSTER_COLORS[1],
        label="PCA (K=1)",
    )
    axis.set(title="PCA: MAE by component count", xlabel="Component count", ylabel="MAE")
    _format_component_axis(axis)
    axis.grid(True, alpha=0.3)
    axis.legend()
    fig.tight_layout()
    fig.savefig(graph_dir / "pca_mae.png", dpi=GRAPH_DPI)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(8, 5))
    if "roc_auc" in baseline_values:
        _plot_baseline(axis, baseline_values["roc_auc"])
    axis.plot(
        pca_frame["components"],
        pca_frame["roc_auc"],
        marker="o",
        color=CLUSTER_COLORS[1],
        label="PCA (K=1)",
    )
    axis.set(
        title="PCA: ROC-AUC by component count",
        xlabel="Component count",
        ylabel="ROC-AUC",
    )
    _format_component_axis(axis)
    axis.grid(True, alpha=0.3)
    axis.legend()
    fig.tight_layout()
    fig.savefig(graph_dir / "pca_roc_auc.png", dpi=GRAPH_DPI)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(8, 6))
    labels, scores = prediction_sets[pca_best_auc["model"]]
    _plot_roc(
        axis,
        labels,
        scores,
        f"PCA p={pca_best_auc['components']}",
        linewidth=2.5,
        color=CLUSTER_COLORS[1],
    )
    _finish_roc(axis, "PCA: ROC curve (best AUC model)")
    axis.legend()
    fig.tight_layout()
    fig.savefig(graph_dir / "pca_roc_curves.png", dpi=GRAPH_DPI)
    plt.close(fig)

    # --- スイッチングPCA単体 ---
    fig, axis = plt.subplots(figsize=(8, 5))
    if "mae" in baseline_values:
        _plot_baseline(axis, baseline_values["mae"])
    for cluster_count, group in switching_frame.groupby("clusters"):
        axis.plot(
            group["components"],
            group["mae"],
            marker="o",
            color=CLUSTER_COLORS[int(cluster_count)],
            label=f"K={cluster_count}",
        )
    axis.set(
        title="Switching PCA: MAE by component count",
        xlabel="Component count",
        ylabel="MAE",
    )
    _format_component_axis(axis)
    axis.grid(True, alpha=0.3)
    axis.legend(title="Clusters")
    fig.tight_layout()
    fig.savefig(graph_dir / "switching_mae.png", dpi=GRAPH_DPI)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(8, 5))
    if "roc_auc" in baseline_values:
        _plot_baseline(axis, baseline_values["roc_auc"])
    for cluster_count, group in switching_frame.groupby("clusters"):
        axis.plot(
            group["components"],
            group["roc_auc"],
            marker="o",
            color=CLUSTER_COLORS[int(cluster_count)],
            label=f"K={cluster_count}",
        )
    axis.set(
        title="Switching PCA: ROC-AUC by component count",
        xlabel="Component count",
        ylabel="ROC-AUC",
    )
    _format_component_axis(axis)
    axis.grid(True, alpha=0.3)
    axis.legend(title="Clusters")
    fig.tight_layout()
    fig.savefig(graph_dir / "switching_roc_auc.png", dpi=GRAPH_DPI)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(8, 6))
    labels, scores = prediction_sets[switch_best_auc["model"]]
    _plot_roc(
        axis,
        labels,
        scores,
        (
            f"Switching K={switch_best_auc['clusters']}, "
            f"p={switch_best_auc['components']}"
        ),
        linewidth=2.5,
        color=CLUSTER_COLORS[int(switch_best_auc["clusters"])],
    )
    _finish_roc(axis, "Switching PCA: ROC curve (best AUC model)")
    axis.legend()
    fig.tight_layout()
    fig.savefig(graph_dir / "switching_roc_curves.png", dpi=GRAPH_DPI)
    plt.close(fig)
