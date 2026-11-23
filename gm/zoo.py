"""v5 item 1: selection among ALREADY-TRAINED candidates -- choosing a pretrained feature extractor for a new task.

Zoo. Feature extractors pretrained on source tasks drawn from the first half of Fashion-MNIST (14x14) and from part
of the digits data (8x8 upsampled to 14x14): 7 sources x 3 architectures x 3 checkpoints (epochs) + 3 untrained
networks = 66 extractors. Sources: classes 0-4, classes 5-9, all 10 classes, 3 coarse classes (tops / footwear /
other), all 10 classes with 40% label noise, random labels, digits.
Targets. 7 tasks from the other half of Fashion-MNIST and from held-out digits, 100-500 training images.
Downstream model: L2 logistic-regression probe (C = 1) on standardised penultimate features.
Ground truth: probe test error. Candidate scores use the TARGET TRAINING SET only:
  transferability estimators  LogME (You et al. 2021), LEEP (Nguyen et al. 2020), NCE (Tran et al. 2019),
                              H-score (Bao et al. 2019)
  measures of this paper      probe training error / NLL, AIC of the probe, mean margin, flip rate under input
                              noise, random-label fit, effective rank of the features
  closed-form shortcuts       LOO error of a ridge classifier on the features; 1-NN LOO error
  resampling references       5-fold CV of the probe; single 20% hold-out
Output: results_zoo/zoo.csv (one row per target x extractor), analysis/zoo_*.csv.
"""
import os, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.ndimage import zoom
from scipy.special import logsumexp, softmax
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

from .data import DATA_DIR
import gzip

torch.set_num_threads(1)
OUT = "results_zoo"; A = "analysis"
EPOCHS = [2, 10, 40]


# ------------------------------------------------------------------ data
def fmnist_all():
    with gzip.open(os.path.join(DATA_DIR, "fm_train_x.gz")) as f:
        X = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 28, 28).astype(np.float32) / 255
    with gzip.open(os.path.join(DATA_DIR, "fm_train_y.gz")) as f:
        y = np.frombuffer(f.read(), np.uint8, offset=8).astype(np.int64)
    X = X.reshape(-1, 14, 2, 14, 2).mean((2, 4))
    return X, y


def digits14():
    d = load_digits()
    X = np.stack([zoom(im / 16.0, 14 / 8, order=1) for im in d.images]).astype(np.float32)
    return X, d.target.astype(np.int64)


COARSE = np.array([0, 0, 0, 0, 0, 1, 0, 1, 2, 1])   # tops/clothing, footwear, bag


def sources():
    X, y = fmnist_all(); rng = np.random.RandomState(0)
    pool = rng.permutation(30000)          # first half of the file: source pool
    Xd, yd = digits14(); dpool = np.random.RandomState(1).permutation(len(yd))[:900]

    def take(mask_fn, n=5000):
        idx = pool[mask_fn(y[pool])][:n]; return X[idx], y[idx]
    S = {}
    Xa, ya = take(lambda t: t < 5); S["fm0-4"] = (Xa, ya)
    Xa, ya = take(lambda t: t >= 5); S["fm5-9"] = (Xa, ya - 5)
    Xa, ya = take(lambda t: t >= 0); S["fm10"] = (Xa, ya)
    S["fm-coarse3"] = (Xa, COARSE[ya])
    yn = ya.copy(); m = rng.rand(len(yn)) < 0.4; yn[m] = (yn[m] + rng.randint(1, 10, m.sum())) % 10
    S["fm10-noise40"] = (Xa, yn)
    S["fm-randlabel"] = (Xa, rng.randint(0, 10, len(ya)))
    S["digits"] = (Xd[dpool], yd[dpool])
    return S


def targets():
    X, y = fmnist_all(); rng = np.random.RandomState(2)
    pool = 30000 + rng.permutation(30000)   # second half: target pool, disjoint from sources
    Xd, yd = digits14(); rest = np.setdiff1d(np.arange(len(yd)), np.random.RandomState(1).permutation(len(yd))[:900])
    T = {}

    def mk(name, classes, n):
        idx = pool[np.isin(y[pool], classes)]
        yy = np.searchsorted(np.sort(classes), y[idx])
        T[name] = (X[idx[:n]], yy[:n], X[idx[n:n + 5000]], yy[n:n + 5000])
    mk("fm5-9_n200", [5, 6, 7, 8, 9], 200)
    mk("fm0-4_n200", [0, 1, 2, 3, 4], 200)
    mk("fm10_n500", list(range(10)), 500)
    mk("fm10_n100", list(range(10)), 100)
    mk("fm_tops3_n300", [0, 2, 6], 300)
    mk("fm_shoes3_n150", [5, 7, 9], 150)
    r = np.random.RandomState(3).permutation(rest)
    T["digits_n300"] = (Xd[r[:300]], yd[r[:300]], Xd[r[300:]], yd[r[300:]])
    return T


# ------------------------------------------------------------------ zoo
class Net(nn.Module):
    def __init__(self, arch, C):
        super().__init__(); self.arch = arch
        if arch == "mlp-wide":
            self.body = nn.Sequential(nn.Flatten(), nn.Linear(196, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU())
            d = 128
        elif arch == "mlp-narrow":
            self.body = nn.Sequential(nn.Flatten(), nn.Linear(196, 64), nn.ReLU())
            d = 64
        else:
            self.body = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                      nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(),
                                      nn.Linear(32 * 3 * 3, 64), nn.ReLU())
            d = 64
        self.head = nn.Linear(d, C)

    def forward(self, x):
        return self.head(self.body(x))


def build_zoo(S, seed=0):
    zoo = []
    for arch in ("mlp-wide", "mlp-narrow", "cnn"):
        torch.manual_seed(seed)
        zoo.append(dict(name=f"untrained/{arch}", source="untrained", arch=arch, epochs=0, net=Net(arch, 10).eval()))
        for sname, (X, y) in S.items():
            torch.manual_seed(seed); C = int(y.max()) + 1
            net = Net(arch, C); opt = torch.optim.Adam(net.parameters(), 1e-3)
            Xt = torch.tensor(X[:, None]); yt = torch.tensor(y)
            ep = 0
            for target_ep in EPOCHS:
                net.train()
                while ep < target_ep:
                    perm = torch.randperm(len(yt))
                    for b in range(0, len(yt), 64):
                        i = perm[b:b + 64]; opt.zero_grad()
                        nn.functional.cross_entropy(net(Xt[i]), yt[i]).backward(); opt.step()
                    ep += 1
                snap = Net(arch, C); snap.load_state_dict(net.state_dict()); snap.eval()
                with torch.no_grad():
                    src_acc = float((net(Xt).argmax(1) == yt).float().mean())
                zoo.append(dict(name=f"{sname}/{arch}/e{target_ep}", source=sname, arch=arch, epochs=target_ep,
                                net=snap, src_train_acc=src_acc))
            print("trained", sname, arch, flush=True)
    return zoo


def feats(net, X):
    with torch.no_grad():
        Xt = torch.tensor(X[:, None]); F = net.body(Xt).numpy(); P = softmax(net(Xt).numpy(), 1)
    return F.astype(np.float64), P


# ------------------------------------------------------------------ transferability estimators
def logme(F, y):
    """LogME (You et al. 2021): mean over classes of the maximised log evidence of Bayesian linear regression on
    the one-hot target, per sample. Fixed-point updates of alpha, beta on the SVD of F."""
    n, d = F.shape; u, s, vh = np.linalg.svd(F, full_matrices=False); s2 = s ** 2
    ev = []
    for c in np.unique(y):
        t = (y == c).astype(float); x = u.T @ t; x2 = x ** 2; res = (t ** 2).sum() - x2.sum()
        a, b = 1.0, 1.0
        for _ in range(50):
            g = (b * s2 / (a + b * s2)).sum()
            m2 = (b ** 2 * s2 * x2 / (a + b * s2) ** 2).sum()
            r2 = (a ** 2 * x2 / (a + b * s2) ** 2).sum() + res
            a_new, b_new = g / (m2 + 1e-12), (n - g) / (r2 + 1e-12)
            if abs(a_new - a) / a < 1e-4 and abs(b_new - b) / b < 1e-4:
                a, b = a_new, b_new; break
            a, b = a_new, b_new
        m2 = (b ** 2 * s2 * x2 / (a + b * s2) ** 2).sum(); r2 = (a ** 2 * x2 / (a + b * s2) ** 2).sum() + res
        e = n / 2 * np.log(b) + d / 2 * np.log(a) - n / 2 * np.log(2 * np.pi) - b / 2 * r2 - a / 2 * m2 \
            - 0.5 * np.log(a + b * s2).sum() - (d - len(s)) / 2 * np.log(a)
        ev.append(e / n)
    return float(np.mean(ev))


def leep(P, y):
    """LEEP (Nguyen et al. 2020) from the source head's probabilities on the target training inputs."""
    C = int(y.max()) + 1
    joint = np.stack([P[y == c].sum(0) for c in range(C)], 1) / len(y)          # z x y
    cond = joint / np.clip(joint.sum(1, keepdims=True), 1e-12, None)
    return float(np.mean(np.log(np.clip((P @ cond)[np.arange(len(y)), y], 1e-12, None))))


def nce(P, y):
    """Negative conditional entropy -H(Y | Z), Z = argmax source label (Tran et al. 2019)."""
    z = P.argmax(1); h = 0.0
    for zz in np.unique(z):
        m = z == zz; p = np.bincount(y[m]) / m.sum(); p = p[p > 0]
        h += m.mean() * -(p * np.log(p)).sum()
    return float(-h)


def hscore(F, y):
    """H-score (Bao et al. 2019): tr(cov(F)^-1 cov(E[F|y]))."""
    Fc = F - F.mean(0); cov = np.cov(Fc.T) + 1e-6 * np.eye(F.shape[1])
    g = np.zeros_like(Fc)
    for c in np.unique(y):
        g[y == c] = Fc[y == c].mean(0)
    return float(np.trace(np.linalg.pinv(cov, rcond=1e-10) @ np.cov(g.T)))


def ridge_loo(F, y, lam=1.0):
    n, C = len(y), int(y.max()) + 1
    Z = np.hstack([F, np.ones((n, 1))]); Y = np.eye(C)[y] * 2 - 1
    H = Z @ np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T); P = H @ Y
    loo = (P - np.diag(H)[:, None] * Y) / (1 - np.diag(H))[:, None]
    return float(np.mean(loo.argmax(1) != y))


def nn1_loo(F, y):
    D = ((F[:, None] - F[None]) ** 2).sum(-1); np.fill_diagonal(D, np.inf)
    return float(np.mean(y[D.argmin(1)] != y))


def eff_rank(F):
    s = np.linalg.svd(F - F.mean(0), compute_uv=False); p = s / s.sum(); p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


# ------------------------------------------------------------------ probe and paper measures
def probe(F, y):
    return LogisticRegression(C=1.0, max_iter=2000).fit(F, y)


def score_candidate(ext, Xtr, ytr, Xte, yte):
    r = {}; t0 = time.time()
    Ftr, Ptr = feats(ext["net"], Xtr); Fte, _ = feats(ext["net"], Xte)
    sc = StandardScaler().fit(Ftr); Z, Zte = np.nan_to_num(sc.transform(Ftr)), np.nan_to_num(sc.transform(Fte))
    t_feat = time.time() - t0
    m = probe(Z, ytr); r["test_err"] = float(np.mean(m.predict(Zte) != yte))
    t1 = time.time(); Pp = m.predict_proba(Z); n = len(ytr); C = Pp.shape[1]
    r["train_err"] = float(np.mean(Pp.argmax(1) != ytr))
    r["train_nll"] = float(-np.log(np.clip(Pp[np.arange(n), ytr], 1e-12, 1)).mean())
    k = (Z.shape[1] + 1) * (C - 1 if C > 2 else 1)
    r["aic"] = r["train_nll"] + k / n; r["bic"] = r["train_nll"] + k * np.log(n) / (2 * n)
    srt = np.sort(Pp, 1); r["neg_margin_mean"] = float(-(Pp[np.arange(n), ytr] - np.where(Pp.argmax(1) == ytr, srt[:, -2], srt[:, -1])).mean())
    r["t_fit_stats"] = time.time() - t1 + t_feat
    t1 = time.time(); rng = np.random.RandomState(0)
    Fn, _ = feats(ext["net"], (Xtr + 0.3 * Xtr.std() * rng.randn(*Xtr.shape)).astype(np.float32))
    r["flip_rate_s03"] = float(np.mean(m.predict(np.nan_to_num(sc.transform(Fn))) != m.predict(Z))); r["t_flip"] = time.time() - t1 + t_feat
    t1 = time.time(); yr = rng.permutation(ytr)
    r["rand_label_fit"] = float(np.mean(probe(Z, yr).predict(Z) != yr)) * -1 + 1 - 1 / C   # higher = more capacity
    r["t_rand"] = time.time() - t1 + t_feat
    r["eff_rank"] = eff_rank(Ftr)
    for nm_, fn, arg in (("logme", logme, Ftr), ("hscore", hscore, Ftr)):
        t1 = time.time(); v = fn(arg, ytr); r[f"neg_{nm_}"] = -v; r[f"t_{nm_}"] = time.time() - t1 + t_feat
    if ext["source"] != "untrained" or True:
        t1 = time.time(); r["neg_leep"] = -leep(Ptr, ytr); r["neg_nce"] = -nce(Ptr, ytr); r["t_leep"] = time.time() - t1 + t_feat
    t1 = time.time(); r["ridge_loo"] = ridge_loo(Z, ytr); r["t_ridge_loo"] = time.time() - t1 + t_feat
    t1 = time.time(); r["nn1_loo"] = nn1_loo(Z, ytr); r["t_nn1_loo"] = time.time() - t1 + t_feat
    t1 = time.time(); e = []
    for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(Z, ytr):
        mm = probe(Z[a], ytr[a]); e.append(np.mean(mm.predict(Z[b]) != ytr[b]) * len(b))
    r["cv_err"] = float(np.sum(e) / n); r["t_cv"] = time.time() - t1 + t_feat
    t1 = time.time(); a, b = next(StratifiedShuffleSplit(1, test_size=0.2, random_state=0).split(Z, ytr))
    r["holdout20"] = float(np.mean(probe(Z[a], ytr[a]).predict(Z[b]) != ytr[b])); r["t_ho"] = time.time() - t1 + t_feat
    return r


def run():
    os.makedirs(OUT, exist_ok=True)
    seed = int(os.environ.get('GM_SEED', '0'))
    S = sources(); T = targets(); zoo = build_zoo(S, seed)
    rows = []
    for tname, (Xtr, ytr, Xte, yte) in T.items():
        for ext in zoo:
            r = score_candidate(ext, Xtr, ytr, Xte, yte)
            r.update(target=tname, extractor=ext["name"], source=ext["source"], arch=ext["arch"], epochs=ext["epochs"],
                     src_train_acc=ext.get("src_train_acc", np.nan), n_train=len(ytr))
            rows.append(r)
        print("target", tname, "done", flush=True)
        pd.DataFrame(rows).to_csv(f"{OUT}/zoo.csv" if seed == 0 else f"{OUT}/zoo_s{seed}.csv", index=False)


# ------------------------------------------------------------------ analysis
MEAS = ["cv_err", "holdout20", "ridge_loo", "nn1_loo", "neg_logme", "neg_leep", "neg_nce", "neg_hscore", "train_err",
        "train_nll", "aic", "bic", "neg_margin_mean", "flip_rate_s03", "rand_label_fit", "eff_rank"]


def analyse():
    from scipy.stats import spearmanr, wilcoxon
    df = pd.read_csv(f"{OUT}/zoo.csv")
    rows = []
    settings = {"all extractors": df}
    # checkpoint selection: candidates = the three checkpoints of one (source, architecture) pair
    ck = df[df.epochs > 0].assign(target=lambda d: d.target + "|" + d.source + "|" + d.arch)
    settings["checkpoint selection"] = ck
    for lab, d in settings.items():
        for t, g in d.groupby("target"):
            if g.test_err.std() == 0:
                continue
            for m in MEAS:
                v = g[m].values
                if np.std(v) == 0:
                    continue
                best = np.isclose(v, v.min())
                rows.append(dict(setting=lab, task=t, measure=m, rho=spearmanr(v, g.test_err).correlation,
                                 regret=100 * (g.test_err.values[best].mean() - g.test_err.min()),
                                 top1=float(g.test_err.values[np.argmin(v)] == g.test_err.min())))
    r = pd.DataFrame(rows); r.to_csv(f"{A}/zoo_tasks.csv", index=False)
    s = r.groupby(["setting", "measure"]).agg(rho=("rho", "mean"), rho_sd=("rho", "std"), regret=("regret", "mean"),
                                               top1=("top1", "mean"), n=("rho", "size")).reset_index()
    pv = {}
    for lab in s.setting.unique():
        x = r[r.setting == lab].pivot_table(index="task", columns="measure", values="rho")
        for m in x.columns:
            if m != "cv_err":
                d_ = (x[m] - x.cv_err).dropna()
                pv[(lab, m)] = wilcoxon(d_).pvalue if len(d_) > 5 and d_.abs().sum() > 0 else np.nan
    s["p_vs_cv"] = [pv.get((a, b), np.nan) for a, b in zip(s.setting, s.measure)]
    tcols = {"cv_err": "t_cv", "holdout20": "t_ho", "ridge_loo": "t_ridge_loo", "nn1_loo": "t_nn1_loo", "neg_logme": "t_logme",
             "neg_leep": "t_leep", "neg_nce": "t_leep", "neg_hscore": "t_hscore", "train_err": "t_fit_stats",
             "train_nll": "t_fit_stats", "aic": "t_fit_stats", "bic": "t_fit_stats", "neg_margin_mean": "t_fit_stats",
             "flip_rate_s03": "t_flip", "rand_label_fit": "t_rand"}
    s["rel_cost"] = [df[tcols[m]].sum() / df.t_cv.sum() if m in tcols else np.nan for m in s.measure]
    # cost net of the shared feature extraction (t_fit_stats ~ feature extraction + negligible statistics)
    s["rel_cost_net"] = [max(df[tcols[m]].sum() - df.t_fit_stats.sum(), 0) / (df.t_cv.sum() - df.t_fit_stats.sum())
                         if m in tcols else np.nan for m in s.measure]
    s.to_csv(f"{A}/zoo_summary.csv", index=False)
    # combination: leave-one-target-out LightGBM on ranks of the training-only scores (no CV/hold-out/LOO)
    import lightgbm as lgb
    sets = {"all training-only scores": ["neg_logme", "neg_leep", "neg_nce", "neg_hscore", "train_err", "train_nll",
                                         "neg_margin_mean", "flip_rate_s03", "rand_label_fit", "eff_rank"],
            "transferability estimators only": ["neg_logme", "neg_leep", "neg_nce", "neg_hscore"],
            "this paper's measures only": ["train_err", "train_nll", "neg_margin_mean", "flip_rate_s03", "rand_label_fit", "eff_rank"]}
    rk = lambda v: (pd.Series(v).rank().values - 1) / max(len(v) - 1, 1)
    out = []
    for lab_, feats_ in sets.items():
        for t in df.target.unique():
            tr, te = df[df.target != t], df[df.target == t]
            X = np.vstack([np.column_stack([rk(g[f]) for f in feats_]) for _, g in tr.groupby("target")])
            y = np.concatenate([rk(g.test_err) for _, g in tr.groupby("target")])
            mdl = lgb.LGBMRegressor(n_estimators=150, learning_rate=0.05, num_leaves=4, min_child_samples=10, verbose=-1).fit(X, y)
            p = mdl.predict(np.column_stack([rk(te[f]) for f in feats_]))
            out.append(dict(features=lab_, task=t, rho=spearmanr(p, te.test_err).correlation,
                            regret=100 * (te.test_err.values[np.argmin(p)] - te.test_err.min())))
    pd.DataFrame(out).to_csv(f"{A}/zoo_meta.csv", index=False)
    print(s[s.setting == "all extractors"].sort_values("rho", ascending=False).round(3).to_string())
    print(s[s.setting == "checkpoint selection"].sort_values("rho", ascending=False).round(3).to_string())
    print("meta (LOTO):", pd.DataFrame(out).groupby("features")[["rho", "regret"]].mean().round(3))
    return s


if __name__ == "__main__":
    import sys
    if "analyse" not in sys.argv:
        run()
    analyse()
