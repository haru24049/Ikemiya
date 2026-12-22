"""テーマ2のPCA・スイッチングPCA分析を実行する。"""

from pathlib import Path

import numpy as np
import pandas as pd

from data_loader import load_theme_data
from evaluation import save_graphs, save_results, score_predictions
from pca_model import predict_test_positions, reconstruct_with_pca
from switching_pca import fit_k_lines, reconstruct_by_cluster

# k-Linesの局所解対策。再起動回数を30回から300回へ増やす。
RANDOM_SEED = 2026
RESTART_COUNT = 300
MAX_ITERATIONS = 100
PCA_COMPONENT_COUNTS = (0, 1, 2, 3, 4, 5, 10, 15, 20)
COMPONENT_COUNTS = (1, 2, 3, 4, 5, 10, 15, 20)


def main() -> None:
    """データ読込から結果CSV・グラフ出力までを順に実行する。"""
    base_dir = Path(__file__).resolve().parent
    output_dir = base_dir / "results"
    data = load_theme_data(base_dir)

    pca_rows = []
    switching_rows = []
    run_rows = []
    prediction_rows = []
    prediction_sets = {}

    # 全ユーザ共通のPCA（p=0はパーソナライズなしの観光地別平均ベースライン）を評価する。
    for component_count in PCA_COMPONENT_COUNTS:
        reconstructed = reconstruct_with_pca(data.train_matrix, component_count)
        scores = predict_test_positions(reconstructed, data.test_users, data.test_places)
        model_name = f"PCA_p{component_count}"
        metrics = score_predictions(data.test_labels, scores)
        pca_rows.append({"model": model_name, "components": component_count, **metrics})
        prediction_sets[model_name] = (data.test_labels, scores)
        for index, score in enumerate(scores):
            prediction_rows.append({"model": model_name, "test_index": index + 1, "score": score})

    # クラスタ分割はPCAの第1主成分直線を基準に一度求め、pごとに復元次元を変える。
    for cluster_count in (2, 3, 4, 5):
        clustering = fit_k_lines(
            data.train_matrix,
            cluster_count,
            random_seed=RANDOM_SEED,
            restart_count=RESTART_COUNT,
            max_iterations=MAX_ITERATIONS,
        )
        cluster_sizes = np.bincount(clustering.labels, minlength=cluster_count)
        best_run_index = int(np.argmin(clustering.run_objectives))
        for run_index, (objective, iterations, converged) in enumerate(
            zip(
                clustering.run_objectives,
                clustering.run_iterations,
                clustering.run_converged,
            ),
            start=1,
        ):
            run_rows.append(
                {
                    "clusters": cluster_count,
                    "restart": run_index,
                    "objective": objective,
                    "iterations": iterations,
                    "converged": converged,
                    "selected": run_index - 1 == best_run_index,
                }
            )

        for component_count in COMPONENT_COUNTS:
            reconstructed = reconstruct_by_cluster(
                data.train_matrix, clustering.labels, component_count
            )
            scores = predict_test_positions(
                reconstructed, data.test_users, data.test_places
            )
            model_name = f"Switching_K{cluster_count}_p{component_count}"
            metrics = score_predictions(data.test_labels, scores)
            switching_rows.append(
                {
                    "model": model_name,
                    "clusters": cluster_count,
                    "components": component_count,
                    "objective": clustering.objective,
                    "random_seed": RANDOM_SEED,
                    "restart_count": RESTART_COUNT,
                    "cluster_sizes": ";".join(map(str, cluster_sizes.tolist())),
                    "iterations": clustering.iterations,
                    "converged": clustering.converged,
                    **metrics,
                }
            )
            prediction_sets[model_name] = (data.test_labels, scores)
            for index, score in enumerate(scores):
                prediction_rows.append(
                    {"model": model_name, "test_index": index + 1, "score": score}
                )

    save_results(output_dir, pca_rows, switching_rows, run_rows, prediction_rows)
    save_graphs(output_dir, pca_rows, switching_rows, prediction_sets)

    print("通常PCAの結果")
    print(pd.DataFrame(pca_rows).to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print("\nスイッチングPCAの結果")
    print(pd.DataFrame(switching_rows).to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\n結果を保存しました: {output_dir}")


if __name__ == "__main__":
    main()

