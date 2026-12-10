import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

import knn  # noqa: E402
import metrics  # noqa: E402


def test_standardizer_uses_train_statistics_and_handles_constant_columns():
    Xtr = np.array([[0.0, 5.0], [2.0, 5.0], [4.0, 5.0]])
    s = knn.Standardizer().fit(Xtr)
    np.testing.assert_allclose(s.mean_, [2.0, 5.0])
    out = s.transform(np.array([[2.0, 7.0]]))
    assert out[0, 0] == 0.0 and out[0, 1] == 2.0          # constant column: std forced to 1


def test_distance_matrix_matches_brute_force():
    rng = np.random.default_rng(0)
    Q, T = rng.normal(size=(5, 4)), rng.normal(size=(7, 4))
    e = knn.distance_matrix(Q, T, "euclidean")
    c = knn.distance_matrix(Q, T, "cosine")
    for i in range(5):
        for j in range(7):
            assert abs(e[i, j] - np.linalg.norm(Q[i] - T[j])) < 1e-4
            cos = Q[i] @ T[j] / (np.linalg.norm(Q[i]) * np.linalg.norm(T[j]))
            assert abs(c[i, j] - (1 - cos)) < 1e-4


def test_one_nn_returns_label_of_closest_train_point():
    Xtr = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]])
    ytr = np.array([0, 1, 2])
    pred = knn.one_nn_predict(Xtr, ytr, np.array([[9.0, 1.0], [1.0, 8.0]]))
    assert list(pred) == [1, 2]


def test_vote_majority_and_tie_broken_by_nearest():
    neigh = np.array([[2, 1, 1, 0, 0],     # K=3: class 1 has 2 votes -> 1
                      [2, 1, 0, 2, 1]])    # K=5: tie 2 vs 1 (2 votes each) -> nearest (2) wins
    assert knn.vote(neigh, 3, 3)[0] == 1
    assert knn.vote(neigh, 5, 3)[1] == 2


def test_grid_search_covers_every_setting_and_prefers_euclidean_then_small_k_on_ties():
    rng = np.random.default_rng(1)
    Xtr = np.vstack([rng.normal(0, 0.1, (20, 2)), rng.normal(5, 0.1, (20, 2))])
    ytr = np.repeat([0, 1], 20)
    rows, best = knn.grid_search(Xtr, ytr, Xtr[::4], ytr[::4])
    assert len(rows) == 8
    assert best == {"metric": "euclidean", "k": 3, "val_acc": 1.0}


def test_metrics():
    y = np.array([0, 0, 1, 1])
    p = np.array([0, 1, 1, 1])
    assert metrics.accuracy(y, p) == 0.75
    cm = metrics.confusion_matrix(y, p, 2)
    assert cm.tolist() == [[1, 1], [0, 2]]
    f1_0, f1_1 = 2 * 1 * 0.5 / 1.5, 2 * (2 / 3) * 1 / (5 / 3)
    assert abs(metrics.macro_f1(y, p, 2) - (f1_0 + f1_1) / 2) < 1e-9
