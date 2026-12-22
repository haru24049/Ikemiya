"""観光地評価CSVを読み込み、二値の学習データと評価対象を作る。"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ThemeData:
    """分析に使う学習行列、テスト位置、正解ラベル。"""

    train_matrix: np.ndarray
    test_users: np.ndarray
    test_places: np.ndarray
    test_labels: np.ndarray


def load_theme_data(data_dir: Path) -> ThemeData:
    """CSVを検証し、1始まりのIDを0始まりの配列添字へ変換する。"""
    train_path = data_dir / "kinki_training.csv"
    test_path = data_dir / "kinki_test.csv"

    train_ratings = pd.read_csv(
        train_path,
        encoding="cp932",
        header=None,
        skipfooter=1,
        engine="python",
        usecols=range(1, 22),
    ).to_numpy(dtype=int)
    test_rows = pd.read_csv(
        test_path,
        encoding="cp932",
        header=None,
        skipfooter=1,
        engine="python",
    ).to_numpy(dtype=int)

    if train_ratings.shape != (70, 21):
        raise ValueError(f"学習データの形状が想定外です: {train_ratings.shape}")
    if test_rows.shape != (56, 3):
        raise ValueError(f"テストデータの形状が想定外です: {test_rows.shape}")

    valid_ratings = {-9999, 1, 2, 3, 4, 5}
    if not set(np.unique(train_ratings)).issubset(valid_ratings):
        raise ValueError("学習データに1～5と-9999以外の値があります")
    if not set(np.unique(test_rows[:, 2])).issubset({1, 2, 3, 4, 5}):
        raise ValueError("テスト評価値に1～5以外の値があります")

    users = test_rows[:, 0] - 1
    places = test_rows[:, 1] - 1
    if np.any((users < 0) | (users >= 70) | (places < 0) | (places >= 21)):
        raise ValueError("テストデータのユーザ番号または観光地番号が範囲外です")

    # 評価値4・5を正例とし、低評価と未評価を0にする。
    train_matrix = np.isin(train_ratings, [4, 5]).astype(float)
    test_labels = (test_rows[:, 2] >= 4).astype(int)

    # テスト対象が学習行列に残っていると正解リークになるため、必ず検査する。
    if np.any(train_matrix[users, places] != 0):
        raise ValueError("テスト対象の評価値が学習行列に残っています")
    if np.unique(test_labels).size != 2:
        raise ValueError("ROC-AUCの計算には正例と負例の両方が必要です")

    return ThemeData(train_matrix, users, places, test_labels)
