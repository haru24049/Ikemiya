"""通常のPCAによる低階数近似とテスト位置の予測。"""

import numpy as np
from sklearn.decomposition import PCA


ZERO_TOLERANCE = 1e-12


def reconstruct_with_pca(matrix: np.ndarray, component_count: int) -> np.ndarray:
    """中心化したPCAで行列を低階数近似する（標準化はしない）。p=0は全体平均。"""
    if component_count == 0:
        reconstructed = np.broadcast_to(matrix.mean(axis=0), matrix.shape).copy()
    else:
        model = PCA(n_components=component_count, svd_solver="full")
        scores = model.fit_transform(matrix)
        reconstructed = model.inverse_transform(scores)
    return np.where(np.abs(reconstructed) < ZERO_TOLERANCE, 0.0, reconstructed)


def predict_test_positions(
    reconstructed: np.ndarray, users: np.ndarray, places: np.ndarray
) -> np.ndarray:
    """復元行列から指定されたユーザ・観光地のスコアを取り出す。"""
    return reconstructed[users, places]
