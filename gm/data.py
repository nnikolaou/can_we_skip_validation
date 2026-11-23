"""Dataset construction for the generalization-measure study.

Every dataset is returned as a dict with standardized train/test splits.
Synthetic datasets get large test sets (so test error is a near-noiseless target);
real datasets use a 50/50 stratified split.
"""
import gzip, os
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification, load_digits, load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

DATA_DIR = os.environ.get("GM_DATA", os.path.join(os.path.dirname(__file__), "..", "data"))


def _finish(name, Xtr, ytr, Xte, yte, kind="tabular", img_shape=None, noise=None, family="real"):
    sc = StandardScaler().fit(Xtr)
    Xtr, Xte = sc.transform(Xtr).astype(np.float32), sc.transform(Xte).astype(np.float32)
    Xtr, Xte = np.nan_to_num(Xtr), np.nan_to_num(Xte)
    le = LabelEncoder().fit(np.concatenate([ytr, yte]))
    return dict(name=name, Xtr=Xtr, ytr=le.transform(ytr).astype(np.int64), Xte=Xte,
                yte=le.transform(yte).astype(np.int64), kind=kind, img_shape=img_shape,
                true_noise=noise, source=family)


def _split(name, X, y, n_train=None, seed=0, **kw):
    Xtr, Xte, ytr, yte = train_test_split(X, y, train_size=n_train or 0.5, stratify=y, random_state=seed)
    return _finish(name, Xtr, ytr, Xte, yte, **kw)


# ---------------------------------------------------------------- synthetic
def synth_linearish(name, n, d, n_inf, n_classes, flip, sep, seed, n_test=10000):
    X, y = make_classification(n_samples=n + n_test, n_features=d, n_informative=n_inf,
                               n_redundant=min(2, d - n_inf), n_classes=n_classes,
                               n_clusters_per_class=2, flip_y=0.0, class_sep=sep, random_state=seed)
    rng = np.random.RandomState(seed + 1)
    y = y.copy()
    m = rng.rand(len(y)) < flip                       # symmetric label noise (train AND test)
    y[m] = rng.randint(0, n_classes, m.sum())
    return _finish(name, X[:n], y[:n], X[n:], y[n:], noise=flip, family="synthetic")


def synth_teacher(name, n, d, n_classes, flip, seed, width=32, n_test=10000):
    """Labels from a random 2-layer tanh teacher network (non-linear, NN-friendly)."""
    rng = np.random.RandomState(seed)
    X = rng.randn(n + n_test, d)
    W1 = rng.randn(d, width) / np.sqrt(d); W2 = rng.randn(width, n_classes) / np.sqrt(width) * 3
    y = np.argmax(np.tanh(X @ W1) @ W2, 1)
    m = rng.rand(len(y)) < flip
    y[m] = rng.randint(0, n_classes, m.sum())
    return _finish(name, X[:n], y[:n], X[n:], y[n:], noise=flip, family="synthetic")


def synth_circles(name, n, d, flip, seed, n_test=10000):
    """Concentric spheres in a k-dim subspace, embedded in d dims with nuisance noise."""
    rng = np.random.RandomState(seed)
    k = 3
    N = n + n_test
    y = rng.randint(0, 2, N)
    Z = rng.randn(N, k); Z /= np.linalg.norm(Z, axis=1, keepdims=True)
    Z *= (1.0 + 0.6 * y)[:, None] + 0.15 * rng.randn(N, 1)
    Q, _ = np.linalg.qr(rng.randn(d, d))
    X = np.hstack([Z, 0.5 * rng.randn(N, d - k)]) @ Q
    m = rng.rand(N) < flip
    y[m] = 1 - y[m]
    return _finish(name, X[:n], y[:n], X[n:], y[n:], noise=flip, family="synthetic")


# ---------------------------------------------------------------- real
def _fmnist(n_train, seed, size=14):
    with gzip.open(os.path.join(DATA_DIR, "fm_train_x.gz")) as f:
        X = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 28, 28).astype(np.float32) / 255
    with gzip.open(os.path.join(DATA_DIR, "fm_train_y.gz")) as f:
        y = np.frombuffer(f.read(), np.uint8, offset=8).astype(np.int64)
    X = X.reshape(-1, size, 28 // size, size, 28 // size).mean((2, 4))  # 2x2 average pool
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(y))
    tr, te = idx[:n_train], idx[n_train:n_train + 10000]
    return _finish(f"fmnist{n_train}", X[tr].reshape(len(tr), -1), y[tr], X[te].reshape(len(te), -1), y[te],
                   kind="image", img_shape=(1, size, size))


def _csv(fname, **kw):
    return pd.read_csv(os.path.join(DATA_DIR, fname), header=None, **kw)


def real_datasets(seed=0):
    out = []
    d = load_digits(); out.append(_split("digits", d.data, d.target, seed=seed, kind="image", img_shape=(1, 8, 8)))
    d = load_breast_cancer(); out.append(_split("breast_cancer", d.data, d.target, seed=seed))
    df = _csv("pima-indians-diabetes.data.csv"); out.append(_split("pima", df.values[:, :-1], df.values[:, -1], seed=seed))
    df = _csv("sonar.csv"); out.append(_split("sonar", df.values[:, :-1].astype(float), df.values[:, -1], seed=seed))
    df = _csv("ionosphere.csv"); out.append(_split("ionosphere", df.values[:, :-1].astype(float), df.values[:, -1], seed=seed))
    df = _csv("winequality-white.csv")
    q = df.values[:, -1]; yq = np.where(q <= 5, 0, np.where(q == 6, 1, 2))
    out.append(_split("wine_white", df.values[:, :-1], yq, n_train=1500, seed=seed))
    df = _csv("abalone.csv")
    Xa = np.hstack([pd.get_dummies(df[0]).values.astype(float), df.values[:, 1:-1].astype(float)])
    r = df.values[:, -1].astype(int); ya = np.where(r <= 8, 0, np.where(r <= 10, 1, 2))
    out.append(_split("abalone", Xa, ya, n_train=1500, seed=seed))
    out.append(_fmnist(1000, seed)); out.append(_fmnist(3000, seed))
    return out


def synthetic_datasets():
    out = []
    # fractional design over n, d, informative ratio, classes, label noise, separation
    grid = [  # n,   d, inf, C, flip, sep
        (200, 10, 5, 2, 0.00, 1.0), (200, 50, 5, 2, 0.10, 1.0), (200, 20, 10, 4, 0.20, 1.5),
        (500, 10, 8, 2, 0.20, 0.7), (500, 50, 20, 4, 0.00, 1.0), (500, 100, 10, 2, 0.10, 1.5),
        (1000, 20, 10, 2, 0.30, 1.0), (1000, 50, 30, 4, 0.10, 0.7), (1000, 10, 5, 4, 0.00, 1.5),
        (2000, 100, 20, 2, 0.20, 1.0), (2000, 20, 15, 4, 0.10, 1.0), (2000, 50, 10, 2, 0.00, 0.7),
    ]
    for i, (n, d, inf, C, flip, sep) in enumerate(grid):
        out.append(synth_linearish(f"syn_mc{i:02d}_n{n}_d{d}_C{C}_f{int(flip*100)}", n, d, inf, C, flip, sep, seed=100 + i))
    out.append(synth_teacher("syn_teacher_n500_d20", 500, 20, 3, 0.05, seed=7))
    out.append(synth_teacher("syn_teacher_n2000_d50_f20", 2000, 50, 3, 0.20, seed=8))
    out.append(synth_circles("syn_spheres_n300_d30", 300, 30, 0.05, seed=9))
    out.append(synth_circles("syn_spheres_n1500_d10_f15", 1500, 10, 0.15, seed=10))
    return out


def all_datasets():
    return synthetic_datasets() + real_datasets()


if __name__ == "__main__":
    for ds in all_datasets():
        print(f"{ds['name']:34s} n={len(ds['ytr']):5d} d={ds['Xtr'].shape[1]:4d} C={len(np.unique(ds['ytr']))} "
              f"nte={len(ds['yte'])} kind={ds['kind']}")


# =========================================================================== v2 extensions
PMLB_NAMES = ["adult", "car_evaluation", "churn", "coil2000", "contraceptive_method", "credit_approval_germany",
              "kr_vs_kp", "magic", "mofn_3_7_10", "nursery", "optdigits", "page_blocks", "pendigits", "phoneme",
              "ring", "satimage", "segmentation", "spambase", "splice", "titanic", "twonorm", "waveform_40",
              "wine_quality_red", "yeast"]
PMLB_URL = "https://media.githubusercontent.com/media/EpistasisLab/pmlb/master/datasets/{0}/{0}.tsv.gz"


def pmlb_dataset(name, seed=0, n_train=1000, max_test=5000):
    """A PMLB classification dataset (Romano et al. 2021), cached under data/pmlb/.
    Classes with fewer than 20 examples are dropped; n_train = min(1000, n/2), test = rest (<= 5000)."""
    path = os.path.join(DATA_DIR, "pmlb", f"{name}.tsv.gz")
    if not os.path.exists(path):
        import urllib.request
        os.makedirs(os.path.dirname(path), exist_ok=True)
        urllib.request.urlretrieve(PMLB_URL.format(name), path)
    df = pd.read_csv(path, sep="\t")
    y = df.pop("target").values
    vc = pd.Series(y).value_counts(); keep = np.isin(y, vc[vc >= 20].index)
    X, y = df.values[keep].astype(float), y[keep]
    ntr = min(n_train, len(y) // 2)
    Xtr, Xte, ytr, yte = train_test_split(X, y, train_size=ntr, stratify=y, random_state=seed)
    Xte, yte = Xte[:max_test], yte[:max_test]
    return _finish(f"pmlb_{name}", Xtr, ytr, Xte, yte, family="pmlb")


def pmlb_datasets():
    return [pmlb_dataset(n) for n in PMLB_NAMES]


def add_shift(ds, strength=1.0, seed=0, size=None):
    """Covariate-shifted test set: importance-resample the test pool along the top principal
    direction of the training inputs (selection bias on x; p(y|x) unchanged)."""
    X, Xte = ds["Xtr"], ds["Xte"]
    v = np.linalg.svd(X - X.mean(0), full_matrices=False)[2][0]
    z = (Xte - X.mean(0)) @ v; z = (z - z.mean()) / (z.std() + 1e-9)
    w = np.exp(strength * z); w /= w.sum()
    m = size or min(2000, len(Xte) // 2)
    idx = np.random.RandomState(seed).choice(len(Xte), m, replace=False, p=w)
    ds["Xsh"], ds["ysh"] = Xte[idx], ds["yte"][idx]
    return ds


def with_train_noise(ds, rate, seed=0):
    """Intervention: flip a fraction `rate` of TRAINING labels uniformly to another class; test stays clean."""
    d = dict(ds); y = ds["ytr"].copy(); C = int(max(ds["ytr"].max(), ds["yte"].max())) + 1
    rng = np.random.RandomState(seed + 11)
    idx = rng.choice(len(y), int(round(rate * len(y))), replace=False)
    y[idx] = (y[idx] + rng.randint(1, C, len(idx))) % C
    d["ytr"] = y; d["name"] = f"{ds['name']}__trnoise{int(rate * 100):02d}"; d["true_noise"] = rate
    d["source"] = "intervention"
    return d


INTERVENTION_BASES = ["syn_mc08_n1000_d10_C4_f0", "syn_teacher_n500_d20", "digits", "pmlb_spambase"]
FIXEDLOSS_DATASETS = ["syn_mc00_n200_d10_C2_f0", "syn_mc03_n500_d10_C2_f20", "syn_mc04_n500_d50_C4_f0",
                      "syn_mc08_n1000_d10_C4_f0", "syn_teacher_n500_d20", "syn_spheres_n300_d30", "breast_cancer",
                      "digits"]


def registry(which):
    """Named dataset collections for the v2 runs."""
    if which == "original":
        return [add_shift(d) for d in all_datasets()]
    if which == "pmlb":
        return [add_shift(d) for d in pmlb_datasets()]
    if which == "noise":
        base = {d["name"]: d for d in all_datasets() + [pmlb_dataset("spambase")]}
        return [with_train_noise(base[b], r) for b in INTERVENTION_BASES for r in (0.0, 0.15, 0.30)]
    if which == "fixedloss":
        return [d for d in all_datasets() if d["name"] in FIXEDLOSS_DATASETS]
    raise ValueError(which)


# =========================================================================== v3 extensions
HARDSHIFT_NAMES = ["adult", "magic", "nursery", "pendigits", "satimage", "optdigits", "spambase", "twonorm",
                   "ring", "waveform_40", "phoneme", "churn"]
LARGE_NAMES = ["phoneme", "twonorm", "waveform_40", "spambase", "satimage", "segmentation"]


def pmlb_hardshift(name, q=0.6, n_train=1000, max_test=5000, seed=0):
    """Extrapolation split: the training pool is the lower 60% of the data along the top principal direction;
    the shifted test set is the upper 40%. An i.i.d. test set is drawn from the remaining training pool."""
    path = os.path.join(DATA_DIR, "pmlb", f"{name}.tsv.gz")
    if not os.path.exists(path):
        pmlb_dataset(name)
    df = pd.read_csv(path, sep="\t"); y = df.pop("target").values; X = df.values.astype(float)
    vc = pd.Series(y).value_counts(); keep = np.isin(y, vc[vc >= 20].index); X, y = X[keep], y[keep]
    Z = (X - X.mean(0)) / (X.std(0) + 1e-9)
    v = np.linalg.svd(Z[np.random.RandomState(seed).choice(len(Z), min(len(Z), 5000), replace=False)], full_matrices=False)[2][0]
    z = Z @ v; thr = np.quantile(z, q)
    pool, out = np.where(z <= thr)[0], np.where(z > thr)[0]
    rng = np.random.RandomState(seed); pool = rng.permutation(pool)
    ntr = min(n_train, len(pool) // 2)
    tr, te = pool[:ntr], pool[ntr:ntr + max_test]
    sh = rng.permutation(out)[:max_test]
    present = np.unique(y[tr])
    te, sh = te[np.isin(y[te], present)], sh[np.isin(y[sh], present)]
    d = _finish(f"hshift_{name}", X[tr], y[tr], X[te], y[te], family="pmlb_hardshift")
    # reuse the same scaler/encoder as _finish: refit identically
    sc = StandardScaler().fit(X[tr]); le = LabelEncoder().fit(np.concatenate([y[tr], y[te]]))
    d["Xsh"] = np.nan_to_num(sc.transform(X[sh]).astype(np.float32)); d["ysh"] = le.transform(y[sh]).astype(np.int64)
    return d


def registry_v3(which):
    if which == "hardshift":
        return [pmlb_hardshift(n) for n in HARDSHIFT_NAMES]
    if which == "large":
        return [pmlb_dataset(n) for n in LARGE_NAMES]
    return registry(which)


# =========================================================================== v5 extensions
def pmlb_resplit(name, split):
    """Repeated outer split: the same PMLB dataset with a different train/test partition (split >= 1)."""
    d = pmlb_dataset(name, seed=split)
    d["replay_name"] = d["name"]; d["name"] = f"{d['name']}__split{split}"; d["split"] = split
    return d


def _fmnist_task(name, classes, n_train, seed=0, noise=0.0, size=14):
    """Image tasks for the CPU-scale CNN study: a subset of Fashion-MNIST classes, optional training-label noise."""
    with gzip.open(os.path.join(DATA_DIR, "fm_train_x.gz")) as f:
        X = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 28, 28).astype(np.float32) / 255
    with gzip.open(os.path.join(DATA_DIR, "fm_train_y.gz")) as f:
        y = np.frombuffer(f.read(), np.uint8, offset=8).astype(np.int64)
    X = X.reshape(-1, size, 28 // size, size, 28 // size).mean((2, 4))
    keep = np.isin(y, classes); X, y = X[keep], y[keep]
    y = np.searchsorted(np.sort(classes), y)
    rng = np.random.RandomState(seed + 31); idx = rng.permutation(len(y))
    tr, te = idx[:n_train], idx[n_train:n_train + 5000]
    ytr = y[tr].copy()
    if noise > 0:
        m = rng.rand(len(ytr)) < noise; C = len(classes)
        ytr[m] = (ytr[m] + rng.randint(1, C, m.sum())) % C
    return _finish(name, X[tr].reshape(len(tr), -1), ytr, X[te].reshape(len(te), -1), y[te], kind="image",
                   img_shape=(1, size, size), noise=noise)


def cnn_tasks():
    from sklearn.datasets import load_digits
    d = load_digits()
    out = [_fmnist(1000, 0), _split("digits", d.data, d.target, seed=0, kind="image", img_shape=(1, 8, 8)),
           _fmnist_task("fm5a_n1000", [0, 1, 2, 3, 4], 1000), _fmnist_task("fm5b_n1000", [5, 6, 7, 8, 9], 1000),
           _fmnist_task("fm_shirt_tshirt_n500", [0, 6], 500), _fmnist_task("fm10_n1000_noise20", list(range(10)), 1000, noise=0.2),
           _fmnist_task("fm_upper_n300", [0, 2, 3, 4, 6], 300)]
    return out


def registry_v5(which):
    if which.startswith("resplit"):
        s = int(which[-1])
        return [pmlb_resplit(n, s) for n in PMLB_NAMES]
    if which == "cnn":
        return cnn_tasks()
    return registry_v3(which)


# =========================================================================== v6: pre-registered external validation
# Selection rule (fixed before any model was trained on them): PMLB classification datasets not used in rounds 1-5,
# >= 600 examples after dropping classes with < 20 examples, <= 100 features, at most one dataset per source family
# (thyroid, mushroom and mfeat variants deduplicated), first 18 in alphabetical order.
EXTERNAL_NAMES = ["agaricus_lepiota", "analcatdata_authorship", "ann_thyroid", "banana", "chess", "credit_approval_australia",
                  "Hill_Valley_with_noise", "krkopt", "led24", "letter", "mfeat_fourier", "monk2", "parity5+5", "texture",
                  "tic_tac_toe", "tokyo1", "vehicle", "vowel"]


def registry_v6(which):
    if which == "external":
        return [pmlb_dataset(n) for n in EXTERNAL_NAMES]
    return registry_v5(which)
