"""k-Linesクラスタリングとクラスター別PCA。"""

from dataclasses import dataclass

import numpy as np
from sklearn.decomposition import PCA


@dataclass(frozen=True)
class KLinesResult:
    """k-Linesの最良分割とマルチスタートの記録。"""

    labels: np.ndarray
    objective: float
    iterations: int
    converged: bool
    run_objectives: tuple[float, ...]
    run_iterations: tuple[int, ...]
    run_converged: tuple[bool, ...]


def _fit_lines(matrix: np.ndarray, labels: np.ndarray, cluster_count: int):
    """各クラスターの中心と第1主成分方向を求める。"""
    centers = np.empty((cluster_count, matrix.shape[1]))
    directions = np.empty_like(centers)
    for cluster_id in range(cluster_count):
        points = matrix[labels == cluster_id]
        if len(points) < 2:
            raise ValueError("k-Linesの各クラスターには2人以上必要です")
        center = points.mean(axis=0)
        centered = points - center
        covariance = centered.T @ centered / len(points)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        centers[cluster_id] = center
        directions[cluster_id] = eigenvectors[:, np.argmax(eigenvalues)]
    return centers, directions


def _squared_line_distances(
    matrix: np.ndarray, centers: np.ndarray, directions: np.ndarray
) -> np.ndarray:
    """各点から各プロトタイプ直線までの二乗距離を計算する。"""
    offsets = matrix[:, None, :] - centers[None, :, :]
    projections = np.sum(offsets * directions[None, :, :], axis=2)
    distances = np.sum(offsets**2, axis=2) - projections**2
    return np.maximum(distances, 0.0)  # 丸め誤差による微小な負値を防ぐ。


def _repair_small_clusters(labels: np.ndarray, distances: np.ndarray) -> np.ndarray:
    """空または1人のクラスターを、余裕のある群から点を移して修復する。"""
    repaired = labels.copy()
    counts = np.bincount(repaired, minlength=distances.shape[1])
    for empty_cluster in np.flatnonzero(counts < 2):
        while counts[empty_cluster] < 2:
            eligible = np.flatnonzero(counts[repaired] > 2)
            if eligible.size == 0:
                raise RuntimeError("クラスター人数を最低2人に保てません")
            current_cost = distances[np.arange(len(repaired)), repaired]
            # 現所属での誤差が最大の点を移し、元クラスターも最低2人を保つ。
            point = eligible[np.argmax(current_cost[eligible])]
            counts[repaired[point]] -= 1
            repaired[point] = empty_cluster
            counts[empty_cluster] += 1
    return repaired


def _run_once(
    matrix: np.ndarray, cluster_count: int, rng: np.random.Generator, max_iterations: int
):
    """1つの初期割当からk-Linesを反復する。"""
    labels = np.arange(len(matrix)) % cluster_count
    rng.shuffle(labels)
    best_labels = labels.copy()
    best_objective = np.inf
    seen_assignments: set[bytes] = set()
    converged = False

    for iteration in range(1, max_iterations + 1):
        assignment_key = labels.tobytes()
        if assignment_key in seen_assignments:
            break
        seen_assignments.add(assignment_key)

        centers, directions = _fit_lines(matrix, labels, cluster_count)
        distances = _squared_line_distances(matrix, centers, directions)
        current_objective = float(distances[np.arange(len(matrix)), labels].sum())
        if current_objective < best_objective:
            best_objective = current_objective
            best_labels = labels.copy()

        updated = _repair_small_clusters(np.argmin(distances, axis=1), distances)
        if np.array_equal(updated, labels):
            converged = True
            break
        labels = updated

    # 最終的に返すラベルに対応する線と目的関数を改めて計算する。
    centers, directions = _fit_lines(matrix, best_labels, cluster_count)
    distances = _squared_line_distances(matrix, centers, directions)
    best_objective = float(distances[np.arange(len(matrix)), best_labels].sum())
    return best_labels, best_objective, iteration, converged


def fit_k_lines(
    matrix: np.ndarray,
    cluster_count: int,
    random_seed: int = 2026,
    restart_count: int = 300,
    max_iterations: int = 100,
) -> KLinesResult:
    """複数の初期値でk-Linesを実行し、目的関数最小の分割を返す。"""
    if cluster_count < 2 or cluster_count * 2 > len(matrix):
        raise ValueError("クラスター数は2以上、かつ各群に2人以上割り当て可能にしてください")

    rng = np.random.default_rng(random_seed)
    candidates = []
    for _ in range(restart_count):
        candidates.append(_run_once(matrix, cluster_count, rng, max_iterations))

    objectives = tuple(result[1] for result in candidates)
    best_index = int(np.argmin(objectives))
    labels, objective, iterations, converged = candidates[best_index]
    return KLinesResult(
        labels=labels,
        objective=objective,
        iterations=iterations,
        converged=converged,
        run_objectives=objectives,
        run_iterations=tuple(result[2] for result in candidates),
        run_converged=tuple(result[3] for result in candidates),
    )


ZERO_TOLERANCE = 1e-12


def reconstruct_by_cluster(
    matrix: np.ndarray, labels: np.ndarray, component_count: int
) -> np.ndarray:
    """各クラスターをPCAで復元し、元のユーザ順にまとめる。"""
    reconstructed = np.empty_like(matrix, dtype=float)
    for cluster_id in np.unique(labels):
        user_indices = np.flatnonzero(labels == cluster_id)
        points = matrix[user_indices]
        effective_components = min(component_count, len(points) - 1, matrix.shape[1])
        model = PCA(n_components=effective_components, svd_solver="full")
        scores = model.fit_transform(points)
        reconstructed[user_indices] = model.inverse_transform(scores)
    # 完全復元や全0列で生じる微小な浮動小数点誤差がROC-AUCの順位付けを歪めるのを防ぐ。
    return np.where(np.abs(reconstructed) < ZERO_TOLERANCE, 0.0, reconstructed)
