"""標準ライブラリのみで動作するPCA・k-means推薦評価シミュレーションデモ。

テーマ2（観光地評価データに対する通常PCA・クラスター別PCAの比較）に合わせ、
3クラスターの潜在嗜好を持つ合成二値評価データを生成し、以下を検証する。

1. ヤコビ法による対称共分散行列の固有値分解と主成分寄与率
2. k-Means++ 初期化マルチスタートによる k-Means クラスタリングと真の群再現精度
3. 非パーソナライズ平均・通常PCA・クラスター別PCAの MAE / ROC-AUC 比較
"""

from __future__ import annotations

from dataclasses import dataclass
import itertools
import math
from pathlib import Path
import platform
import random
import sys

RANDOM_SEED = 2026
NUM_CLUSTERS = 3
USERS_PER_CLUSTER = 20
NUM_USERS = NUM_CLUSTERS * USERS_PER_CLUSTER
NUM_ITEMS = 15
ITEMS_PER_CLUSTER = NUM_ITEMS // NUM_CLUSTERS
OBSERVATION_RATE = 0.80
PREFERRED_PROB = 0.85
OTHER_PROB = 0.15
GRADIENT_SCALE = 0.08

KMEANS_RESTARTS = 30
KMEANS_MAX_ITER = 100
ZERO_TOLERANCE = 1e-12

PCA_COMPONENTS = (0, 1, 2, 3, 5, 10, 15)
CLUSTER_PCA_COMPONENTS = (0, 1, 2, 3, 5, 10)


@dataclass(frozen=True)
class SyntheticDataset:
    """合成二値評価データセット。"""

    train_matrix: list[list[float]]
    test_users: list[int]
    test_items: list[int]
    test_labels: list[int]
    true_clusters: list[int]
    observed_count: int


@dataclass(frozen=True)
class KMeansResult:
    """k-Means マルチスタートの最良結果。"""

    labels: list[int]
    centers: list[list[float]]
    sse: float
    iterations: int
    converged: bool
    converged_runs: int


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def generate_synthetic_dataset(seed: int = RANDOM_SEED) -> SyntheticDataset:
    """3つの嗜好クラスターを持つ合成0-1評価行列とテストデータを生成する。"""
    rng = random.Random(seed)
    true_clusters = [user // USERS_PER_CLUSTER for user in range(NUM_USERS)]
    full_ratings: list[list[int]] = []
    observed_mask: list[list[bool]] = []

    for user in range(NUM_USERS):
        cluster_id = true_clusters[user]
        pref_start = cluster_id * ITEMS_PER_CLUSTER
        pref_end = pref_start + ITEMS_PER_CLUSTER
        latent_grad = rng.gauss(0.0, 1.0)

        user_ratings: list[int] = []
        user_observed: list[bool] = []
        for item in range(NUM_ITEMS):
            base_prob = PREFERRED_PROB if pref_start <= item < pref_end else OTHER_PROB
            slope = ((item % ITEMS_PER_CLUSTER) - (ITEMS_PER_CLUSTER - 1) / 2.0) / 2.0
            prob = _clamp(base_prob + GRADIENT_SCALE * latent_grad * slope, 0.05, 0.95)
            user_ratings.append(1 if rng.random() < prob else 0)
            user_observed.append(rng.random() < OBSERVATION_RATE)

        obs_indices = [idx for idx, flag in enumerate(user_observed) if flag]
        while len(obs_indices) < 2:
            unobs = [idx for idx, flag in enumerate(user_observed) if not flag]
            chosen = rng.choice(unobs)
            user_observed[chosen] = True
            obs_indices.append(chosen)

        full_ratings.append(user_ratings)
        observed_mask.append(user_observed)

    train_matrix = [[0.0] * NUM_ITEMS for _ in range(NUM_USERS)]
    test_users: list[int] = []
    test_items: list[int] = []
    test_labels: list[int] = []
    observed_count = 0

    for user in range(NUM_USERS):
        obs_indices = [idx for idx, flag in enumerate(observed_mask[user]) if flag]
        test_item = rng.choice(obs_indices)
        for item in obs_indices:
            if item == test_item:
                continue
            train_matrix[user][item] = float(full_ratings[user][item])
            observed_count += 1
        test_users.append(user)
        test_items.append(test_item)
        test_labels.append(full_ratings[user][test_item])

    # 正解リークがないこと、正例と負例の両方を含むことを検証する。
    for user, item in zip(test_users, test_items):
        if train_matrix[user][item] != 0.0:
            raise ValueError(f"テスト位置に学習値が残っています: ({user}, {item})")
    if len(set(test_labels)) != 2:
        raise ValueError("ROC-AUCの計算には正例と負例の両方が必要です")

    return SyntheticDataset(
        train_matrix=train_matrix,
        test_users=test_users,
        test_items=test_items,
        test_labels=test_labels,
        true_clusters=true_clusters,
        observed_count=observed_count,
    )


def _column_means(matrix: list[list[float]]) -> list[float]:
    n_rows = len(matrix)
    n_cols = len(matrix[0])
    means = [0.0] * n_cols
    for row in matrix:
        for j in range(n_cols):
            means[j] += row[j]
    return [value / n_rows for value in means]


def _center_matrix(matrix: list[list[float]]) -> tuple[list[list[float]], list[float]]:
    means = _column_means(matrix)
    centered = [
        [row[j] - means[j] for j in range(len(means))]
        for row in matrix
    ]
    return centered, means


def _covariance_matrix(centered: list[list[float]]) -> list[list[float]]:
    n_rows = len(centered)
    n_cols = len(centered[0])
    cov = [[0.0] * n_cols for _ in range(n_cols)]
    for row in centered:
        for i in range(n_cols):
            ri = row[i]
            for j in range(i, n_cols):
                cov[i][j] += ri * row[j]
    scale = 1.0 / n_rows
    for i in range(n_cols):
        for j in range(i, n_cols):
            value = cov[i][j] * scale
            cov[i][j] = value
            cov[j][i] = value
    return cov


def jacobi_eigen_symmetric(
    matrix: list[list[float]], max_sweeps: int = 100, tol: float = 1e-12
) -> tuple[list[float], list[list[float]]]:
    """ヤコビ法で実対称行列の固有値・固有ベクトルを降順で返す。"""
    dim = len(matrix)
    a = [row[:] for row in matrix]
    v = [[1.0 if i == j else 0.0 for j in range(dim)] for i in range(dim)]

    for _ in range(max_sweeps):
        max_off = 0.0
        for p in range(dim - 1):
            for q in range(p + 1, dim):
                apq = a[p][q]
                if abs(apq) <= tol:
                    continue
                if abs(apq) > max_off:
                    max_off = abs(apq)
                app = a[p][p]
                aqq = a[q][q]
                tau = (aqq - app) / (2.0 * apq)
                if tau >= 0.0:
                    t = 1.0 / (tau + math.sqrt(1.0 + tau * tau))
                else:
                    t = -1.0 / (-tau + math.sqrt(1.0 + tau * tau))
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c

                a[p][p] = app - t * apq
                a[q][q] = aqq + t * apq
                a[p][q] = 0.0
                a[q][p] = 0.0

                for k in range(dim):
                    if k == p or k == q:
                        continue
                    akp = a[k][p]
                    akq = a[k][q]
                    new_kp = c * akp - s * akq
                    new_kq = s * akp + c * akq
                    a[k][p] = new_kp
                    a[p][k] = new_kp
                    a[k][q] = new_kq
                    a[q][k] = new_kq

                for k in range(dim):
                    vkp = v[k][p]
                    vkq = v[k][q]
                    v[k][p] = c * vkp - s * vkq
                    v[k][q] = s * vkp + c * vkq
        if max_off <= tol:
            break

    pairs = [
        (a[i][i], [v[row][i] for row in range(dim)])
        for i in range(dim)
    ]
    pairs.sort(key=lambda item: item[0], reverse=True)
    eigenvalues = [item[0] for item in pairs]
    eigenvectors = [item[1] for item in pairs]
    return eigenvalues, eigenvectors


def compute_pca_explained_variance_ratio(matrix: list[list[float]]) -> list[float]:
    """中心化のみのPCAにおける各主成分の寄与率を返す。"""
    centered, _ = _center_matrix(matrix)
    cov = _covariance_matrix(centered)
    eigenvalues, _ = jacobi_eigen_symmetric(cov)
    clipped = [max(ev, 0.0) for ev in eigenvalues]
    total = sum(clipped)
    if total == 0.0:
        return [0.0 for _ in clipped]
    return [ev / total for ev in clipped]


def reconstruct_with_pca(
    matrix: list[list[float]], component_count: int
) -> list[list[float]]:
    """中心化のみ（標準化なし）のPCAで低階数近似復元する。"""
    n_rows = len(matrix)
    n_cols = len(matrix[0])
    centered, means = _center_matrix(matrix)
    effective_p = min(component_count, max(0, n_rows - 1), n_cols)

    if effective_p == 0:
        reconstructed = [means[:] for _ in range(n_rows)]
    else:
        cov = _covariance_matrix(centered)
        _, eigenvectors = jacobi_eigen_symmetric(cov)
        basis = eigenvectors[:effective_p]
        reconstructed = []
        for row in centered:
            scores = [
                sum(row[j] * vec[j] for j in range(n_cols))
                for vec in basis
            ]
            rec_row = []
            for j in range(n_cols):
                val = means[j] + sum(scores[k] * basis[k][j] for k in range(effective_p))
                rec_row.append(0.0 if abs(val) < ZERO_TOLERANCE else val)
            reconstructed.append(rec_row)
        return reconstructed

    return [
        [0.0 if abs(val) < ZERO_TOLERANCE else val for val in row]
        for row in reconstructed
    ]


def _squared_distance(a: list[float], b: list[float]) -> float:
    return sum((x - y) ** 2 for x, y in zip(a, b))


def _init_kmeans_pp(
    matrix: list[list[float]], cluster_count: int, rng: random.Random
) -> list[list[float]]:
    centers = [rng.choice(matrix)[:]]
    while len(centers) < cluster_count:
        dist_sq = [
            min(_squared_distance(point, center) for center in centers)
            for point in matrix
        ]
        total = sum(dist_sq)
        if total == 0.0:
            centers.append(rng.choice(matrix)[:])
            continue
        threshold = rng.random() * total
        cumulative = 0.0
        chosen = matrix[-1]
        for point, d2 in zip(matrix, dist_sq):
            cumulative += d2
            if cumulative >= threshold:
                chosen = point
                break
        centers.append(chosen[:])
    return centers


def _repair_empty_clusters(
    labels: list[int],
    matrix: list[list[float]],
    centers: list[list[float]],
    cluster_count: int,
) -> list[int]:
    repaired = labels[:]
    counts = [0] * cluster_count
    for label in repaired:
        counts[label] += 1

    for empty_id in range(cluster_count):
        if counts[empty_id] > 0:
            continue
        eligible = [idx for idx, label in enumerate(repaired) if counts[label] > 1]
        if not eligible:
            raise RuntimeError("空クラスターを修復できません")
        donor = max(
            eligible,
            key=lambda idx: _squared_distance(matrix[idx], centers[repaired[idx]]),
        )
        counts[repaired[donor]] -= 1
        repaired[donor] = empty_id
        counts[empty_id] += 1
    return repaired


def _compute_centers(
    matrix: list[list[float]], labels: list[int], cluster_count: int
) -> list[list[float]]:
    n_cols = len(matrix[0])
    sums = [[0.0] * n_cols for _ in range(cluster_count)]
    counts = [0] * cluster_count
    for point, label in zip(matrix, labels):
        counts[label] += 1
        target = sums[label]
        for j in range(n_cols):
            target[j] += point[j]
    return [
        [value / counts[cid] for value in sums[cid]]
        for cid in range(cluster_count)
    ]


def fit_kmeans(
    matrix: list[list[float]],
    cluster_count: int,
    random_seed: int = RANDOM_SEED,
    restart_count: int = KMEANS_RESTARTS,
    max_iter: int = KMEANS_MAX_ITER,
) -> KMeansResult:
    """k-Means++ 初期化マルチスタートで最小SSEのクラスター分割を返す。"""
    rng = random.Random(random_seed)
    best_labels: list[int] = []
    best_centers: list[list[float]] = []
    best_sse = math.inf
    best_iterations = 0
    best_converged = False
    converged_runs = 0

    for _ in range(restart_count):
        centers = _init_kmeans_pp(matrix, cluster_count, rng)
        labels: list[int] = []
        converged = False
        iterations = 0

        for step in range(1, max_iter + 1):
            iterations = step
            updated = [
                min(range(cluster_count), key=lambda cid: _squared_distance(point, centers[cid]))
                for point in matrix
            ]
            updated = _repair_empty_clusters(updated, matrix, centers, cluster_count)
            if updated == labels:
                converged = True
                break
            labels = updated
            centers = _compute_centers(matrix, labels, cluster_count)

        if converged:
            converged_runs += 1
        sse = sum(
            _squared_distance(point, centers[label])
            for point, label in zip(matrix, labels)
        )
        if sse < best_sse:
            best_sse = sse
            best_labels = labels[:]
            best_centers = [center[:] for center in centers]
            best_iterations = iterations
            best_converged = converged

    return KMeansResult(
        labels=best_labels,
        centers=best_centers,
        sse=best_sse,
        iterations=best_iterations,
        converged=best_converged,
        converged_runs=converged_runs,
    )


def compute_cluster_accuracy(
    true_labels: list[int], pred_labels: list[int], cluster_count: int
) -> float:
    """ラベル順列の最良対応でクラスタリング精度を算出する。"""
    best_correct = 0
    for perm in itertools.permutations(range(cluster_count)):
        correct = sum(
            1
            for true_id, pred_id in zip(true_labels, pred_labels)
            if perm[pred_id] == true_id
        )
        if correct > best_correct:
            best_correct = correct
    return best_correct / len(true_labels)


def reconstruct_by_cluster_pca(
    matrix: list[list[float]], labels: list[int], component_count: int
) -> list[list[float]]:
    """各クラスターごとにPCA復元を行い、元のユーザ順に並べ直す。"""
    reconstructed = [[0.0] * len(matrix[0]) for _ in range(len(matrix))]
    cluster_ids = sorted(set(labels))
    for cluster_id in cluster_ids:
        indices = [idx for idx, label in enumerate(labels) if label == cluster_id]
        submatrix = [matrix[idx] for idx in indices]
        sub_rec = reconstruct_with_pca(submatrix, component_count)
        for row_idx, rec_row in zip(indices, sub_rec):
            reconstructed[row_idx] = rec_row
    return reconstructed


def compute_mae(labels: list[int], scores: list[float]) -> float:
    """平均絶対誤差（MAE）を計算する。"""
    return sum(abs(float(y) - s) for y, s in zip(labels, scores)) / len(labels)


def compute_roc_auc(labels: list[int], scores: list[float]) -> float:
    """同点を0.5として扱う厳密なペアワイズ比較でROC-AUCを計算する。"""
    pos_scores = [s for y, s in zip(labels, scores) if y == 1]
    neg_scores = [s for y, s in zip(labels, scores) if y == 0]
    if not pos_scores or not neg_scores:
        raise ValueError("正例と負例の両方が必要です")
    wins = 0.0
    for p in pos_scores:
        for n in neg_scores:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos_scores) * len(neg_scores))


def main() -> None:
    """シミュレーションを実行し、結果の概要を標準出力とresult.txtへ保存する。"""
    dataset = generate_synthetic_dataset(RANDOM_SEED)
    train_ones = sum(int(val == 1.0) for row in dataset.train_matrix for val in row)
    total_cells = NUM_USERS * NUM_ITEMS
    test_pos = sum(dataset.test_labels)
    test_neg = len(dataset.test_labels) - test_pos

    explained_ratios = compute_pca_explained_variance_ratio(dataset.train_matrix)
    kmeans = fit_kmeans(
        dataset.train_matrix,
        NUM_CLUSTERS,
        random_seed=RANDOM_SEED,
        restart_count=KMEANS_RESTARTS,
        max_iter=KMEANS_MAX_ITER,
    )
    cluster_sizes = [kmeans.labels.count(cid) for cid in range(NUM_CLUSTERS)]
    cluster_accuracy = compute_cluster_accuracy(
        dataset.true_clusters, kmeans.labels, NUM_CLUSTERS
    )

    results: list[tuple[str, int, int, float, float]] = []
    for p in PCA_COMPONENTS:
        reconstructed = reconstruct_with_pca(dataset.train_matrix, p)
        scores = [
            reconstructed[u][j]
            for u, j in zip(dataset.test_users, dataset.test_items)
        ]
        results.append(
            (
                f"PCA (K=1, p={p})" if p > 0 else "Baseline Mean (K=1, p=0)",
                1,
                p,
                compute_mae(dataset.test_labels, scores),
                compute_roc_auc(dataset.test_labels, scores),
            )
        )

    for p in CLUSTER_PCA_COMPONENTS:
        reconstructed = reconstruct_by_cluster_pca(
            dataset.train_matrix, kmeans.labels, p
        )
        scores = [
            reconstructed[u][j]
            for u, j in zip(dataset.test_users, dataset.test_items)
        ]
        results.append(
            (
                f"k-Means+PCA (K={NUM_CLUSTERS}, p={p})",
                NUM_CLUSTERS,
                p,
                compute_mae(dataset.test_labels, scores),
                compute_roc_auc(dataset.test_labels, scores),
            )
        )

    baseline = results[0]
    best_auc = max(results, key=lambda row: row[4])
    best_mae = min(results, key=lambda row: row[3])
    best_pca_auc = max(
        (row for row in results if row[1] == 1 and row[2] >= 1),
        key=lambda row: row[4],
    )
    best_cluster_auc = max(
        (row for row in results if row[1] == NUM_CLUSTERS),
        key=lambda row: row[4],
    )

    lines: list[str] = [
        "=== PCA / k-Means 推薦評価シミュレーション結果 ===",
        f"実行環境: Python {platform.python_version()}（標準ライブラリのみ使用）",
        f"乱数シード: {RANDOM_SEED}",
        f"データ規模: {NUM_USERS}ユーザ x {NUM_ITEMS}アイテム（真クラスター数={NUM_CLUSTERS}, 各{USERS_PER_CLUSTER}人）",
        f"観測率設定: {OBSERVATION_RATE:.2f} / 学習行列の観測セル数: {dataset.observed_count} / {total_cells}（うち正例1: {train_ones}件）",
        f"テスト件数: {len(dataset.test_labels)}件（正例1: {test_pos}件, 負例0: {test_neg}件, 正例率: {test_pos / len(dataset.test_labels):.1%}）",
        "リーク検査: 全テストセルが学習行列上で 0.0 であることを確認済み",
        "",
        "[1] 通常PCA 寄与率（上位5成分）",
    ]
    cumulative = 0.0
    for idx, ratio in enumerate(explained_ratios[:5], start=1):
        cumulative += ratio
        lines.append(f"  PC{idx}: 寄与率={ratio:.4f} (累積={cumulative:.4f})")

    lines.extend(
        [
            "",
            f"[2] k-Means クラスタリング結果（K={NUM_CLUSTERS}, マルチスタート={KMEANS_RESTARTS}回）",
            f"  最良SSE: {kmeans.sse:.4f}",
            f"  収束試行数: {kmeans.converged_runs} / {KMEANS_RESTARTS}（採用解 反復回数={kmeans.iterations}, 収束={kmeans.converged}）",
            f"  予測クラスター人数: {cluster_sizes}",
            f"  真クラスター再現精度（最良順列対応）: {cluster_accuracy:.4f} ({round(cluster_accuracy * NUM_USERS)}/{NUM_USERS})",
            "",
            "[3] 推薦評価比較（MAE / ROC-AUC）",
            f"  {'モデル':<28} {'K':>2} {'p':>3} {'MAE':>8} {'ROC-AUC':>9} {'AUC差(vs基準)':>14}",
            "  " + "-" * 69,
        ]
    )

    for name, k_val, p_val, mae, auc in results:
        diff = auc - baseline[4]
        lines.append(
            f"  {name:<28} {k_val:>2} {p_val:>3} {mae:>8.4f} {auc:>9.4f} {diff:>+14.4f}"
        )

    lines.extend(
        [
            "",
            "[4] 要約・考察",
            f"  ベースライン ({baseline[0]}): MAE={baseline[3]:.4f}, ROC-AUC={baseline[4]:.4f}",
            f"  通常PCA最良AUC ({best_pca_auc[0]}): MAE={best_pca_auc[3]:.4f}, ROC-AUC={best_pca_auc[4]:.4f} (基準比 {best_pca_auc[4] - baseline[4]:+.4f})",
            f"  k-Means+PCA最良AUC ({best_cluster_auc[0]}): MAE={best_cluster_auc[3]:.4f}, ROC-AUC={best_cluster_auc[4]:.4f} (基準比 {best_cluster_auc[4] - baseline[4]:+.4f})",
            f"  全体最良ROC-AUC: {best_auc[0]} (ROC-AUC={best_auc[4]:.4f}, MAE={best_auc[3]:.4f})",
            f"  全体最良MAE: {best_mae[0]} (MAE={best_mae[3]:.4f}, ROC-AUC={best_mae[4]:.4f})",
            "  - 低次元PCAやk-Meansによる群分割後の平均・低次元復元は、非パーソナライズ平均を上回る。",
            "  - 高次元（例: p=10, 15）では学習行列内の未観測・テスト位置の 0 まで忠実に復元し、汎化性能が低下する。",
        ]
    )

    report = "\n".join(lines) + "\n"
    output_path = Path(__file__).resolve().parent / "result.txt"
    output_path.write_text(report, encoding="utf-8")
    print(report, end="")
    print(f"\n保存先: {output_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
