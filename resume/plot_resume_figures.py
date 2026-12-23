"""保存済みCSV/JSONデータからレジュメおよびPowerPoint用の高解像度グラフを描画する。

ルール:
- 実験は再実行せず、resume/data/ の保存済み数値ファイルのみを読み込む。
- グラフ上部にタイトル（plt.title 等）を入れない（説明はWordの図下部キャプションに記載）。
- 解像度は 600 DPI（300 DPI以上）。
- A4 2段組に縮小してもPowerPointに流用しても読みやすい軸ラベル・目盛り・凡例サイズを設定する。
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MultipleLocator

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
FIG_DIR = BASE_DIR / "figures"

GRAPH_DPI = 600

# 色覚多様性にも配慮した視認性の高い配色（既存実験のクラスター配色を継承）
CLUSTER_STYLES = {
    1: {"color": "#1f77b4", "marker": "o", "lw": 2.3, "ms": 5.8, "label": "通常PCA (K=1)"},
    2: {"color": "#ff7f0e", "marker": "s", "lw": 2.0, "ms": 5.4, "label": "Switching (K=2)"},
    3: {"color": "#2ca02c", "marker": "^", "lw": 2.0, "ms": 5.6, "label": "Switching (K=3)"},
    4: {"color": "#d62728", "marker": "D", "lw": 2.6, "ms": 5.8, "label": "Switching (K=4)"},
    5: {"color": "#9467bd", "marker": "v", "lw": 2.0, "ms": 5.6, "label": "Switching (K=5)"},
}


def configure_matplotlib() -> str:
    """日本語対応サンセリフフォントと高視認性スタイルを設定する。"""
    candidates = [
        "Noto Sans CJK JP",
        "IPAexGothic",
        "Yu Gothic",
        "Meiryo",
        "DejaVu Sans",
    ]
    available = {f.name for f in fm.fontManager.ttflist}
    chosen = next((name for name in candidates if name in available), "DejaVu Sans")
    plt.rcParams.update(
        {
            "font.family": chosen,
            "axes.unicode_minus": False,
            "axes.labelsize": 14.5,
            "xtick.labelsize": 13.0,
            "ytick.labelsize": 13.0,
            "legend.fontsize": 11.5,
            "axes.linewidth": 1.0,
            "grid.linewidth": 0.7,
            "grid.alpha": 0.32,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.06,
        }
    )
    return chosen


def load_saved_data() -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """resume/data/ の保存済み数値データのみを読み込む。"""
    with (DATA_DIR / "resume_experiment_data.json").open(encoding="utf-8") as f:
        meta = json.load(f)
    method_df = pd.read_csv(DATA_DIR / "method_comparison.csv")
    pca_df = pd.read_csv(DATA_DIR / "pca_sweep.csv")
    sw_df = pd.read_csv(DATA_DIR / "switching_pca_sweep.csv")
    roc_df = pd.read_csv(DATA_DIR / "roc_curves.csv")
    return meta, method_df, pca_df, sw_df, roc_df


def plot_fig1_roc_auc_by_components(
    method_df: pd.DataFrame, pca_df: pd.DataFrame, sw_df: pd.DataFrame
) -> Path:
    """図1: 主成分数 p に対する ROC-AUC 推移と GroupLens 系基準線の比較。"""
    m = method_df.set_index("method_id")
    mean_auc = float(m.loc["non_personalized_mean", "roc_auc"])
    gl_auc = float(m.loc["grouplens_all", "roc_auc"])
    km_gl_auc = float(m.loc["kmeans_grouplens_best_auc", "roc_auc"])

    fig, ax = plt.subplots(figsize=(6.0, 4.0))

    # 比較対象（メモリベース・非パーソナライズ平均）の基準線
    ax.axhline(
        km_gl_auc,
        linestyle="-.",
        color="#008080",
        linewidth=1.9,
        zorder=2,
        label=f"k-Means+GL (K=2: {km_gl_auc:.3f})",
    )
    ax.axhline(
        gl_auc,
        linestyle="--",
        color="#444444",
        linewidth=1.7,
        zorder=2,
        label=f"GroupLens ({gl_auc:.3f})",
    )
    ax.axhline(
        mean_auc,
        linestyle=":",
        color="#777777",
        linewidth=1.7,
        zorder=2,
        label=f"非パーソナライズ平均 ({mean_auc:.3f})",
    )

    # 通常PCA (K=1)
    st1 = CLUSTER_STYLES[1]
    ax.plot(
        pca_df["components"],
        pca_df["roc_auc"],
        color=st1["color"],
        marker=st1["marker"],
        linewidth=st1["lw"],
        markersize=st1["ms"],
        zorder=4,
        label=st1["label"],
    )

    # スイッチングPCA (K=2..5)
    for k in (2, 3, 4, 5):
        sub = sw_df.loc[sw_df["clusters"] == k].sort_values("components")
        st = CLUSTER_STYLES[k]
        ax.plot(
            sub["components"],
            sub["roc_auc"],
            color=st["color"],
            marker=st["marker"],
            linewidth=st["lw"],
            markersize=st["ms"],
            zorder=5 if k == 4 else 3,
            label=st["label"],
        )

    # 最良点（K=4, p=5）の強調マーカーと簡潔な注釈
    best_row = sw_df.loc[sw_df["roc_auc"].idxmax()]
    ax.annotate(
        f"最良 {best_row['roc_auc']:.4f}\n(K={int(best_row['clusters'])}, p={int(best_row['components'])})",
        xy=(best_row["components"], best_row["roc_auc"]),
        xytext=(7.3, 0.768),
        fontsize=10.5,
        fontweight="bold",
        color="#b31b1b",
        arrowprops={"arrowstyle": "->", "color": "#b31b1b", "lw": 1.3},
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": "#d62728", "alpha": 0.92},
        zorder=6,
    )

    ax.set_xlabel("主成分数 p")
    ax.set_ylabel("ROC-AUC")
    ax.set_xlim(-0.6, 20.8)
    ax.set_ylim(0.26, 0.84)
    ax.xaxis.set_major_locator(MultipleLocator(2))
    ax.yaxis.set_major_locator(MultipleLocator(0.1))
    ax.grid(True)

    # 曲線と重ならないようグラフ下部に2列で大きめ凡例を配置
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.48, -0.18),
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="#cccccc",
        columnspacing=1.25,
        handlelength=2.1,
        handletextpad=0.5,
        borderpad=0.45,
        labelspacing=0.35,
    )

    out_path = FIG_DIR / "fig1_roc_auc_by_components.png"
    fig.savefig(out_path, dpi=GRAPH_DPI)
    plt.close(fig)
    return out_path


def plot_fig2_roc_curves(roc_df: pd.DataFrame) -> Path:
    """図2: 最良モデルのROC曲線比較（非パーソナライズ平均・通常PCA・スイッチングPCA）。"""
    fig, ax = plt.subplots(figsize=(6.0, 4.0))

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle=":",
        color="#888888",
        linewidth=1.5,
        label="ランダム予測 (AUC=0.500)",
    )

    curve_specs = [
        ("PCA_p0", "非パーソナライズ平均", "p=0", "#666666", "--", 2.0, 2),
        ("PCA_p2", "通常PCA", "p=2", CLUSTER_STYLES[1]["color"], "-", 2.4, 3),
        ("Switching_K4_p5", "スイッチングPCA", "K=4, p=5", CLUSTER_STYLES[4]["color"], "-", 2.8, 4),
    ]

    for model_name, display_name, cond, color, ls, lw, z in curve_specs:
        sub = roc_df.loc[roc_df["model"] == model_name]
        auc_val = float(sub["roc_auc"].iloc[0])
        ax.plot(
            sub["fpr"],
            sub["tpr"],
            color=color,
            linestyle=ls,
            linewidth=lw,
            zorder=z,
            label=f"{display_name} ({cond}, AUC={auc_val:.3f})",
        )

    ax.set_xlabel("偽陽性率 (FPR)")
    ax.set_ylabel("真陽性率 (TPR)")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.03)
    ax.xaxis.set_major_locator(MultipleLocator(0.2))
    ax.yaxis.set_major_locator(MultipleLocator(0.2))
    ax.grid(True)

    # 凡例を図1と同じ高さ・下部配置に揃えることで2枚並べたときのプロット領域高さを一致させる
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.48, -0.18),
        ncol=1,
        frameon=True,
        facecolor="white",
        edgecolor="#cccccc",
        handlelength=2.2,
        handletextpad=0.6,
        borderpad=0.45,
        labelspacing=0.35,
    )

    out_path = FIG_DIR / "fig2_roc_curves.png"
    fig.savefig(out_path, dpi=GRAPH_DPI)
    plt.close(fig)
    return out_path


def plot_fig3_mae_by_components(
    meta: dict, method_df: pd.DataFrame, pca_df: pd.DataFrame, sw_df: pd.DataFrame
) -> Path:
    """図3（PPT・補足用）: 主成分数 p に対する MAE 推移と基準線比較。"""
    m = method_df.set_index("method_id")
    mean_mae = float(m.loc["non_personalized_mean", "mae"])
    gl_mae = float(m.loc["grouplens_all", "mae"])
    km_gl_mae = float(m.loc["kmeans_grouplens_best_mae", "mae"])
    const_mae = float(meta["dataset"]["const_one_mae"])

    fig, ax = plt.subplots(figsize=(6.0, 4.5))

    ax.axhline(mean_mae, linestyle=":", color="#777777", linewidth=1.6, label=f"非パーソナライズ平均 ({mean_mae:.3f})")
    ax.axhline(gl_mae, linestyle="--", color="#444444", linewidth=1.6, label=f"GroupLens 全員 ({gl_mae:.3f})")
    ax.axhline(km_gl_mae, linestyle="-.", color="#008080", linewidth=1.8, label=f"k-Means+GroupLens (K=8: {km_gl_mae:.3f})")
    ax.axhline(const_mae, linestyle=(0, (3, 2, 1, 2)), color="#333333", linewidth=1.5, label=f"全件1予測下限 ({const_mae:.3f})")

    st1 = CLUSTER_STYLES[1]
    ax.plot(
        pca_df["components"],
        pca_df["mae"],
        color=st1["color"],
        marker=st1["marker"],
        linewidth=st1["lw"],
        markersize=st1["ms"],
        label=st1["label"],
    )
    for k in (2, 3, 4, 5):
        sub = sw_df.loc[sw_df["clusters"] == k].sort_values("components")
        st = CLUSTER_STYLES[k]
        ax.plot(
            sub["components"],
            sub["mae"],
            color=st["color"],
            marker=st["marker"],
            linewidth=st["lw"],
            markersize=st["ms"],
            label=st["label"],
        )

    ax.set_xlabel("主成分数 p")
    ax.set_ylabel("MAE")
    ax.set_xlim(-0.6, 20.8)
    ax.set_ylim(0.41, 0.62)
    ax.xaxis.set_major_locator(MultipleLocator(2))
    ax.grid(True)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.48, -0.17),
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="#cccccc",
        fontsize=10.0,
        columnspacing=0.9,
        handlelength=2.1,
    )

    out_path = FIG_DIR / "fig3_mae_by_components.png"
    fig.savefig(out_path, dpi=GRAPH_DPI)
    plt.close(fig)
    return out_path


def plot_fig4_method_comparison_bar(method_df: pd.DataFrame) -> Path:
    """図4（PPT・補足用）: 全手法の最良ROC-AUC比較（k-Means+GroupLensは±SD誤差棒付き）。"""
    order = [
        ("non_personalized_mean", "非パーソナライズ\n平均 (p=0)", "#7f7f7f"),
        ("pca_best", "通常PCA\n(K=1, p=2)", "#1f77b4"),
        ("grouplens_all", "GroupLens\n(全員)", "#5f9ea0"),
        ("kmeans_grouplens_best_auc", "k-Means+\nGroupLens\n(K=2)", "#008080"),
        ("switching_pca_best_auc", "スイッチング\nPCA\n(K=4, p=5)", "#d62728"),
    ]
    m = method_df.set_index("method_id")
    labels = [x[1] for x in order]
    vals = [float(m.loc[x[0], "roc_auc"]) for x in order]
    sds = [0.0 if pd.isna(m.loc[x[0], "roc_auc_sd"]) else float(m.loc[x[0], "roc_auc_sd"]) for x in order]
    colors = [x[2] for x in order]

    fig, ax = plt.subplots(figsize=(6.8, 4.1))
    x = np.arange(len(labels))
    bars = ax.bar(
        x,
        vals,
        width=0.58,
        color=colors,
        edgecolor="#222222",
        linewidth=0.9,
        yerr=[sd if sd > 0 else np.nan for sd in sds],
        capsize=5,
        error_kw={"ecolor": "#222222", "elinewidth": 1.4},
    )

    for bar, val, sd in zip(bars, vals, sds):
        top = val + sd + 0.012
        text = f"{val:.4f}\n(±{sd:.4f})" if sd > 0 else f"{val:.4f}"
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            top,
            text,
            ha="center",
            va="bottom",
            fontsize=10.5,
            fontweight="bold",
        )

    ax.axhline(0.5, linestyle=":", color="#888888", linewidth=1.2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10.5)
    ax.set_ylabel("ROC-AUC")
    ax.set_ylim(0.40, 0.85)
    ax.grid(True, axis="y")

    out_path = FIG_DIR / "fig4_method_comparison_bar.png"
    fig.savefig(out_path, dpi=GRAPH_DPI)
    plt.close(fig)
    return out_path


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    font_used = configure_matplotlib()
    meta, method_df, pca_df, sw_df, roc_df = load_saved_data()

    outputs = [
        plot_fig1_roc_auc_by_components(method_df, pca_df, sw_df),
        plot_fig2_roc_curves(roc_df),
        plot_fig3_mae_by_components(meta, method_df, pca_df, sw_df),
        plot_fig4_method_comparison_bar(method_df),
    ]
    print(f"Font used: {font_used}, DPI: {GRAPH_DPI}")
    for path in outputs:
        print(f"  - {path.name} ({path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
