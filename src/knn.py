"""1-NN and K-NN classifiers written from scratch with NumPy only (no scikit-learn neighbours).

Rules from the brief
  * every feature is standardised with TRAIN statistics only (Standardizer.fit on TRAIN)
  * distances are computed in a vectorised way (matrix products), looping over chunks of query images
  * 1-NN: label of the closest TRAIN image
  * K-NN: majority vote of the K nearest TRAIN images (uniform weights); ties are broken by the nearest
    neighbour (the class that contains the closest of the tied neighbours wins)
  * grid search on VAL over K in {3, 5, 9, 15} and distance in {euclidean, cosine}
"""
import numpy as np


class Standardizer:
    """z-score each feature with TRAIN mean / std. Constant features get std = 1 (they become 0)."""

    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        self.mean_ = X.mean(axis=0)
        std = X.std(axis=0)
        std[std < 1e-12] = 1.0
        self.std_ = std
        return self

    def transform(self, X):
        return ((np.asarray(X, dtype=np.float64) - self.mean_) / self.std_).astype(np.float32)

    def fit_transform(self, X):
        return self.fit(X).transform(X)


def distance_matrix(Q, T, metric='euclidean'):
    """Distances between every row of Q (queries) and every row of T (train). Shape (len(Q), len(T))."""
    Q = np.asarray(Q, dtype=np.float32)
    T = np.asarray(T, dtype=np.float32)
    if metric == 'euclidean':
        d2 = (Q ** 2).sum(1)[:, None] + (T ** 2).sum(1)[None, :] - 2.0 * (Q @ T.T)
        return np.sqrt(np.maximum(d2, 0.0))
    if metric == 'cosine':
        qn = np.linalg.norm(Q, axis=1, keepdims=True)
        tn = np.linalg.norm(T, axis=1, keepdims=True)
        qn[qn == 0] = 1.0
        tn[tn == 0] = 1.0
        return 1.0 - (Q / qn) @ (T / tn).T
    raise ValueError(metric)


def nearest_labels(Xtrain, ytrain, Xquery, kmax, metric='euclidean', chunk=512):
    """Labels of the kmax nearest TRAIN images of every query, sorted from nearest to farthest."""
    ytrain = np.asarray(ytrain)
    out = np.empty((len(Xquery), kmax), dtype=ytrain.dtype)
    for s in range(0, len(Xquery), chunk):
        d = distance_matrix(Xquery[s:s + chunk], Xtrain, metric)
        part = np.argpartition(d, kmax - 1, axis=1)[:, :kmax]                 # the kmax smallest (unsorted)
        order = np.take_along_axis(d, part, axis=1).argsort(axis=1, kind='stable')
        out[s:s + chunk] = ytrain[np.take_along_axis(part, order, axis=1)]
    return out


def vote(neigh_labels, k, n_classes):
    """Majority vote among the first k (nearest) labels of each row. Ties -> the nearest neighbour decides."""
    pred = np.empty(len(neigh_labels), dtype=neigh_labels.dtype)
    for i, row in enumerate(neigh_labels[:, :k]):
        counts = np.bincount(row, minlength=n_classes)
        best = np.flatnonzero(counts == counts.max())
        if len(best) == 1:
            pred[i] = best[0]
        else:
            pred[i] = next(l for l in row if l in best)                       # row is sorted nearest-first
    return pred


def knn_predict_multi(Xtrain, ytrain, Xquery, ks, metric='euclidean', n_classes=None):
    """Predictions for several K at once (the distances are computed only once). Returns {k: predictions}."""
    n_classes = n_classes or int(np.max(ytrain)) + 1
    nl = nearest_labels(Xtrain, ytrain, Xquery, max(ks), metric)
    return {k: vote(nl, k, n_classes) for k in ks}


def knn_predict(Xtrain, ytrain, Xquery, k=1, metric='euclidean', n_classes=None):
    return knn_predict_multi(Xtrain, ytrain, Xquery, [k], metric, n_classes)[k]


def one_nn_predict(Xtrain, ytrain, Xquery):
    """1-NN with the Euclidean distance (no settings)."""
    return knn_predict(Xtrain, ytrain, Xquery, k=1, metric='euclidean')


def grid_search(Xtrain, ytrain, Xval, yval, ks=(3, 5, 9, 15), metrics=('euclidean', 'cosine'), n_classes=None):
    """Try every (K, distance) on VAL. Features must already be standardised with TRAIN statistics.

    Returns (rows, best): rows = list of dicts {metric, k, val_acc}; best = the row with the highest VAL accuracy
    (ties: Euclidean before cosine, then the smaller K).
    """
    yval = np.asarray(yval)
    rows = []
    for metric in metrics:
        preds = knn_predict_multi(Xtrain, ytrain, Xval, list(ks), metric, n_classes)
        for k in ks:
            rows.append({'metric': metric, 'k': k, 'val_acc': float((preds[k] == yval).mean())})
    best = max(rows, key=lambda r: (r['val_acc'], -metrics.index(r['metric']), -r['k']))
    return rows, best
