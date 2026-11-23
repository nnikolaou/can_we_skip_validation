"""Data meta-features (computed from training data only) for the conditional analysis."""
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.linear_model import LogisticRegression
from .data import all_datasets


def twonn_id(X, max_n=2000, seed=0):
    rng = np.random.RandomState(seed)
    if len(X) > max_n:
        X = X[rng.choice(len(X), max_n, replace=False)]
    d, _ = NearestNeighbors(n_neighbors=3).fit(X).kneighbors(X)
    mu = d[:, 2] / np.maximum(d[:, 1], 1e-12)
    mu = mu[np.isfinite(mu) & (mu > 1)]
    return float(len(mu) / np.log(mu).sum())


def fisher_f1(X, y):
    """Max over features of the Fisher discriminant ratio (between-class / within-class variance)."""
    mu = X.mean(0); num = 0; den = 0
    for c in np.unique(y):
        Xc = X[y == c]; p = len(Xc) / len(X)
        num = num + p * (Xc.mean(0) - mu) ** 2
        den = den + p * Xc.var(0)
    return float(np.max(num / (den + 1e-12)))


def n1(X, y):
    _, ind = NearestNeighbors(n_neighbors=2).fit(X).kneighbors(X)
    return float(np.mean(y[ind[:, 1]] != y))


def data_meta(ds):
    X, y = ds["Xtr"], ds["ytr"]
    n, d = X.shape; C = int(y.max()) + 1
    p = np.bincount(y) / n
    lin = LogisticRegression(C=100, max_iter=3000).fit(X, y)
    return dict(dataset=ds["name"], source=ds["source"], kind=ds["kind"], n=n, d=d, n_classes=C,
                log_n=np.log10(n), log_n_over_d=np.log10(n / d),
                class_entropy=float(-(p * np.log(p + 1e-12)).sum() / np.log(C)),
                imbalance=float(p.max() / p.min()), intrinsic_dim=twonn_id(X),
                id_ratio=twonn_id(X) / d, fisher_f1=fisher_f1(X, y), n1_boundary=n1(X, y),
                linear_train_err=float(np.mean(lin.predict(X) != y)),
                true_label_noise=ds["true_noise"] if ds["true_noise"] is not None else np.nan)


if __name__ == "__main__":
    df = pd.DataFrame([data_meta(ds) for ds in all_datasets()])
    df.to_csv("data_meta.csv", index=False)
    print(df.round(3).to_string())
