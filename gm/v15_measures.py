"""v15: measures from the earlier comprehensive studies that the benchmark did not yet contain.

Every quantity uses only the training data and the trained model; retraining-based ones refit the same configuration
on resamples of the TRAINING data, as CV does. Orientation: lower = predicted better generalization (scores that the
literature reads as "higher is better" are negated a priori).

All families
  boot632, boot632p   .632 and .632+ bootstrap estimates of test error (Efron 1983; Efron & Tibshirani 1997), from
                      B = 10 stratified bootstrap refits (leave-one-out bootstrap error on the out-of-bag points)
  fcmi                functional conditional mutual information (Harutyunyan et al. 2021; the f-CMI version of the
                      CMI framework of Steinke & Zakynthinou 2020), estimated from the TRAINING set alone: the n training
                      points form n/2 random pairs (the "supersample"), K = 10 subsets choose one point of each pair
                      (5 random selections and their complements), the configuration is refitted on each, and the
                      plug-in mutual information between each pair's selection bit and the pair's two predicted labels
                      is averaged over pairs (nats)
  fcmi_bound          the corresponding bound on the expected 0-1 gap, (1/m) sum_i sqrt(2 I_i)
  fcmi_bound_err      training error + fcmi_bound (a bound-based selection score)
  fcmi_heldout_err    error of the K subset models on the unselected member of each pair (a by-product of the
                      f-CMI estimate, i.e. a 2-fold-CV-like resampling estimate)
  mix_err             error on mixup points lambda*x_i + (1-lambda)*x_j, lambda ~ U(0.6, 0.9), labelled y_i
                      (mixup consistency, after the PGDL entry of Natekar & Sharma)
  aug_err, aug_flip   error on, and fraction of changed predictions under, label-preserving augmentation of the
                      training points (images: random shifts of up to 2 pixels, 1 for 8x8 images; tabular data: swap
                      noise, each feature replaced by that of a random training point with probability 0.15)
                      (augmentation robustness, after Natekar & Sharma and Kashyap et al. in PGDL)
Probabilistic families with a linear read-out (logistic regression; MLP and CNN read-out layer)
  waic, psis_loo      minus the expected log pointwise predictive density per point by WAIC (Watanabe 2010) and by
                      Pareto-smoothed importance-sampling LOO (Vehtari et al. 2017), from S = 200 draws of a Laplace
                      posterior of the (read-out) weights; psis_khat_frac = fraction of points with Pareto k > 0.7
Networks only
  neg_hmargin_q50/q25 minus the median / lower quartile of the normalised margin distribution at the input and hidden
                      layers (Jiang et al. 2019): margin / ||d margin / d h_l|| / sqrt(total variance of h_l), averaged
                      over layers
  lgg_var, lgg_var_mean  label variation on a 10-nearest-neighbour cosine-similarity graph of the penultimate (and,
                      averaged, all hidden) representations of the training points (Lassance et al. 2020, PGDL)
  neg_gi, neg_pal     minus the Gini coefficient / Palma ratio of the drops of the training-accuracy perturbation-
                      response curve when Gaussian noise of increasing size is added to the penultimate representation
                      (Schiff et al. 2021). Oriented a priori: an accuracy loss concentrated at large perturbations
                      (high Gini) indicates a representation robust to small perturbations.
  neg_gradnorm, neg_snip, neg_grasp, neg_log_synflow, neg_naswot  zero-cost NAS proxies computed on the network at
                      initialisation on a batch of 64 training points (Abdelfattah et al. 2021; Mellor et al. 2021);
                      higher proxy = better architecture, hence negated
  log_ntk_cond        log condition number of the empirical neural tangent kernel at initialisation on the same batch
                      (TE-NAS, Chen et al. 2021); lower = better trainability
"""
import time
import numpy as np

B_BOOT, K_FCMI, S_POST = 10, 10, 200


# ---------------------------------------------------------------- generic helpers
def _pred(m, X):
    return np.asarray(m.predict(X))


def _strat_boot(y, rng):
    idx = [rng.choice(np.where(y == c)[0], int((y == c).sum()), replace=True) for c in np.unique(y)]
    return np.concatenate(idx)


def bootstrap632(fit_fn, model, X, y, B=B_BOOT, seed=0):
    rng = np.random.RandomState(seed + 632)
    n = len(y)
    err_sum, cnt = np.zeros(n), np.zeros(n)
    for _ in range(B):
        idx = _strat_boot(y, rng)
        oob = np.setdiff1d(np.arange(n), idx)
        if len(oob) == 0:
            continue
        m = fit_fn(X[idx], y[idx])
        err_sum[oob] += _pred(m, X[oob]) != y[oob]; cnt[oob] += 1
    ok = cnt > 0
    err1 = float(np.mean(err_sum[ok] / cnt[ok]))
    p_full = _pred(model, X)
    err = float(np.mean(p_full != y))
    classes = np.unique(np.concatenate([y, p_full]))
    gamma = float(sum(np.mean(y == c) * (1 - np.mean(p_full == c)) for c in classes))
    e632 = 0.368 * err + 0.632 * err1
    err1p = min(err1, gamma)
    R = (err1p - err) / (gamma - err) if (err1p > err and gamma > err) else 0.0
    R = float(np.clip(R, 0, 1))
    w = 0.632 / (1 - 0.368 * R)
    return {"boot632": e632, "boot632p": (1 - w) * err + w * err1p, "boot_loo_err": err1}


def _plugin_mi(u, c):
    """Plug-in mutual information (nats) between binary u and discrete codes c (1-d arrays of equal length)."""
    K = len(u); mi = 0.0
    for uv in (0, 1):
        pu = np.mean(u == uv)
        if pu == 0:
            continue
        for cv in np.unique(c):
            puc = np.mean((u == uv) & (c == cv))
            if puc > 0:
                mi += puc * np.log(puc / (pu * np.mean(c == cv)))
    return mi


def fcmi(fit_fn, model, X, y, K=K_FCMI, seed=0):
    rng = np.random.RandomState(seed + 7)
    n = len(y); m = n // 2
    perm = rng.permutation(n)[:2 * m]
    Z0, Z1 = perm[0::2], perm[1::2]
    U, P0, P1, held = [], [], [], []
    for _ in range(K // 2):
        u = rng.randint(0, 2, m)
        for uu in (u, 1 - u):
            tr = np.where(uu == 0, Z0, Z1); te = np.where(uu == 0, Z1, Z0)
            mod = fit_fn(X[tr], y[tr])
            p0, p1 = _pred(mod, X[Z0]), _pred(mod, X[Z1])
            U.append(uu); P0.append(p0); P1.append(p1)
            held.append(np.mean(np.where(uu == 0, p1, p0) != y[te]))
    U, P0, P1 = np.array(U), np.array(P0), np.array(P1)
    Cmax = int(max(P0.max(), P1.max(), y.max())) + 1
    I = np.array([_plugin_mi(U[:, i], P0[:, i] * Cmax + P1[:, i]) for i in range(m)])
    tr_err = float(np.mean(_pred(model, X) != y))
    bound = float(np.mean(np.sqrt(2 * I)))
    return {"fcmi": float(I.mean()), "fcmi_bound": bound, "fcmi_bound_err": tr_err + bound,
            "fcmi_heldout_err": float(np.mean(held))}


def mixup_aug(model, X, y, ds, seed=0):
    rng = np.random.RandomState(seed + 11)
    n = len(y); out = {}
    p0 = _pred(model, X)
    j = rng.permutation(n); lam = rng.uniform(0.6, 0.9, (n, 1))
    out["mix_err"] = float(np.mean(_pred(model, (lam * X + (1 - lam) * X[j]).astype(X.dtype)) != y))
    shape = ds.get("img_shape")
    if shape:
        c, H, W = shape; s = 1 if H <= 8 else 2
        Xi = X.reshape(n, c, H, W); Xa = np.zeros_like(Xi)
        fill = Xi.min()
        for i in range(n):
            dy, dx = rng.randint(-s, s + 1, 2)
            img = np.full_like(Xi[i], fill)
            ys, yd = (slice(dy, H), slice(0, H - dy)) if dy >= 0 else (slice(0, H + dy), slice(-dy, H))
            xs, xd = (slice(dx, W), slice(0, W - dx)) if dx >= 0 else (slice(0, W + dx), slice(-dx, W))
            img[:, ys, xs] = Xi[i][:, yd, xd]
            Xa[i] = img
        Xa = Xa.reshape(n, -1)
    else:
        mask = rng.rand(*X.shape) < 0.15            # swap noise: each replaced cell comes from a random
        rows = rng.randint(0, n, X.shape)             # training point, same feature
        Xa = np.where(mask, X[rows, np.arange(X.shape[1])[None, :]], X)
    pa = _pred(model, Xa.astype(X.dtype))
    out["aug_err"] = float(np.mean(pa != y)); out["aug_flip"] = float(np.mean(pa != p0))
    return out


# ---------------------------------------------------------------- WAIC / PSIS-LOO on a linear read-out
def _gpdfit(x):
    """Zhang & Stephens (2009) generalized Pareto fit with the weak prior used in PSIS (x ascending, > 0)."""
    n = len(x); prior_bs, prior_k = 3, 10
    m_est = 30 + int(np.sqrt(n))
    b = 1 - np.sqrt(m_est / (np.arange(1, m_est + 1) - 0.5))
    b /= prior_bs * x[int(n / 4 + 0.5) - 1]
    b += 1 / x[-1]
    k = np.log1p(-b[:, None] * x).mean(axis=1)
    ls = n * (np.log(-(b / k)) - k - 1)
    w = 1 / np.exp(ls - ls[:, None]).sum(axis=1)
    keep = w >= 10 * np.finfo(float).eps
    w, b = w[keep] / w[keep].sum(), b[keep]
    bp = np.sum(b * w)
    kp = np.log1p(-bp * x).mean()
    sigma = -kp / bp
    kp = (n * kp + prior_k * 0.5) / (n + prior_k)
    return kp, sigma


def _psis_one(lw):
    S = len(lw); lw = lw - lw.max()
    M = int(min(S / 5, 3 * np.sqrt(S)))
    order = np.argsort(lw); cut = lw[order[-M - 1]]
    tail_idx = order[-M:]
    x = np.exp(lw[tail_idx]) - np.exp(cut)
    if np.all(x <= 0) or M < 5:
        return lw, np.inf
    xs = np.sort(x)
    xs = np.clip(xs, 1e-300, None)
    k, sigma = _gpdfit(xs)
    if not np.isfinite(k):
        return lw, np.inf
    p = (np.arange(1, M + 1) - 0.5) / M
    q = (-sigma * np.log1p(-p)) if abs(k) < 1e-10 else sigma * np.expm1(-k * np.log1p(-p)) / k
    new = np.log(q + np.exp(cut))
    lw = lw.copy(); lw[tail_idx[np.argsort(x)]] = new
    lw = np.minimum(lw, 0.0)
    return lw, k


def _lse(a, axis):
    m = a.max(axis=axis, keepdims=True)
    return (m + np.log(np.exp(a - m).sum(axis=axis, keepdims=True))).squeeze(axis)


def waic_psis(Phi, Wb, y, prior_prec, binary=False, S=S_POST, seed=0, max_full=1500):
    """Phi: n x h features; Wb: K x (h+1) read-out weights (last column = bias); binary: K = 1 logit for class 1.
    Laplace posterior with the GGN Hessian (full if K*(h+1) <= max_full, else diagonal)."""
    rng = np.random.RandomState(seed + 13)
    n = len(y); Phi1 = np.hstack([Phi, np.ones((n, 1))]).astype(np.float64)
    K, h1 = Wb.shape
    def logits(T):                                 # T: K x h1 -> n x C
        Z = Phi1 @ T.T
        return np.hstack([np.zeros((n, 1)), Z]) if binary else Z
    L = logits(Wb); L -= L.max(1, keepdims=True); P = np.exp(L); P /= P.sum(1, keepdims=True)
    Pk = P[:, 1:2] if binary else P                # n x K
    pp = np.full(K * h1, float(prior_prec)); pp[h1 - 1::h1] = 1e-4   # (almost) flat prior on the biases
    D = K * h1
    if D <= max_full:
        H = np.zeros((D, D))
        for a in range(K):
            for b in range(K):
                A = (Pk[:, a] * ((a == b) - Pk[:, b])) if not binary else Pk[:, 0] * (1 - Pk[:, 0])
                H[a * h1:(a + 1) * h1, b * h1:(b + 1) * h1] = Phi1.T @ (A[:, None] * Phi1)
        H[np.diag_indices(D)] += pp
        Lc = np.linalg.cholesky(np.linalg.inv(H + 1e-8 * np.eye(D)))
        draws = Wb.reshape(-1)[None, :] + rng.randn(S, D) @ Lc.T
    else:
        A = Pk * (1 - Pk) if not binary else Pk * (1 - Pk)                     # n x K
        Hd = (A.T @ (Phi1 ** 2)).reshape(-1) + pp
        draws = Wb.reshape(-1)[None, :] + rng.randn(S, D) / np.sqrt(Hd)[None, :]
    ll = np.empty((S, n))
    for s in range(S):
        Ls = logits(draws[s].reshape(K, h1))
        ll[s] = Ls[np.arange(n), y] - _lse(Ls, 1)
    lppd = _lse(ll, 0) - np.log(S)
    pw = ll.var(0, ddof=1)
    out = {"waic": float(-(lppd - pw).mean())}
    elpd, ks = np.empty(n), np.empty(n)
    for i in range(n):
        lw, ks[i] = _psis_one(-ll[:, i])
        elpd[i] = _lse(lw + ll[:, i], 0) - _lse(lw, 0)
    out["psis_loo"] = float(-elpd.mean()); out["psis_khat_frac"] = float(np.mean(ks > 0.7))
    return out


def logreg_waic(model, X, y):
    lr = model[-1]
    Phi = X if len(model) == 1 else model[:-1].transform(X)
    Wb = np.hstack([lr.coef_, lr.intercept_[:, None]])
    yy = np.searchsorted(lr.classes_, y)
    return waic_psis(Phi, Wb, yy, 1.0 / lr.C, binary=len(lr.classes_) == 2)


# ---------------------------------------------------------------- network-specific
def _nn_measures(model, cfg, X, y, ds, seed=0, max_eval=500):
    import torch, torch.nn as nn, torch.nn.functional as F
    from torch.func import functional_call, vmap, grad
    out, T = {}, {}
    net = model.net; net.eval()
    rng = np.random.RandomState(seed + 17)
    idx = rng.choice(len(y), min(len(y), max_eval), replace=False)
    Xt = model._t(X[idx]); yt = torch.as_tensor(y[idx])
    mods = list(net)
    wl = [i for i, mmod in enumerate(mods) if isinstance(mmod, (nn.Linear, nn.Conv2d))]

    def forward_reps(x):
        reps, h = [], x
        for i, mmod in enumerate(mods):
            if i in wl:
                if not h.requires_grad:
                    h.requires_grad_(True)
                reps.append(h)
            h = mmod(h)
        return reps, h

    # ---- hidden-layer margin distribution (Jiang et al. 2019)
    t0 = time.perf_counter()
    x0 = Xt.clone().requires_grad_(True)
    reps, logits = forward_reps(x0)
    for r in reps:
        r.retain_grad()
    oth = logits.detach().clone(); oth[torch.arange(len(yt)), yt] = -1e9
    j = oth.argmax(1)
    marg = logits[torch.arange(len(yt)), yt] - logits[torch.arange(len(yt)), j]
    gr = torch.autograd.grad(marg.sum(), reps)
    q50, q25 = [], []
    md = marg.detach().numpy()
    for r, g in zip(reps, gr):
        gn = g.reshape(len(yt), -1).norm(dim=1).numpy() + 1e-12
        tv = np.sqrt(r.detach().reshape(len(yt), -1).var(0).sum().item()) + 1e-12
        d = md / gn / tv
        q50.append(np.median(d)); q25.append(np.percentile(d, 25))
    out["neg_hmargin_q50"] = -float(np.mean(q50)); out["neg_hmargin_q25"] = -float(np.mean(q25))
    T["t_nn_hmargin"] = time.perf_counter() - t0

    # ---- latent geometry graph label variation (Lassance et al. 2020)
    t0 = time.perf_counter()
    with torch.no_grad():
        reps_ng = []
        h = Xt
        for i, mmod in enumerate(mods):
            if i in wl:
                reps_ng.append(h.reshape(len(yt), -1).numpy().astype(np.float64))
            h = mmod(h)
    yv = y[idx]

    def lgg(Z, k=10):
        Zn = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)
        Sm = Zn @ Zn.T; np.fill_diagonal(Sm, -np.inf)
        nb = np.argsort(-Sm, axis=1)[:, :k]
        w = np.clip(np.take_along_axis(Sm, nb, 1), 0, None)
        diff = yv[nb] != yv[:, None]
        return float((w * diff).sum() / (w.sum() + 1e-12))
    hidden = reps_ng[1:]                       # representations after the input layer
    out["lgg_var"] = lgg(hidden[-1]) if hidden else np.nan
    out["lgg_var_mean"] = float(np.mean([lgg(Z) for Z in hidden])) if hidden else np.nan
    T["t_nn_lgg"] = time.perf_counter() - t0

    # ---- perturbation-response curve on the penultimate representation (Schiff et al. 2021)
    t0 = time.perf_counter()
    with torch.no_grad():
        Zp = torch.as_tensor(reps_ng[-1], dtype=torch.float32)
        head = mods[wl[-1]]
        sd = Zp.std(0, keepdim=True) + 1e-8
        alphas = np.linspace(0, 3, 31); acc = []
        g = torch.Generator().manual_seed(seed)
        for a in alphas:
            accs = [(head(Zp + a * sd * torch.randn(Zp.shape, generator=g)).argmax(1) == yt).float().mean().item() for _ in range(3)]
            acc.append(np.mean(accs))
    drops = np.clip(-np.diff(acc), 0, None)
    if drops.sum() <= 0:
        gi, pal = 0.0, 0.0
    else:
        s = np.sort(drops); nd = len(s); cum = np.cumsum(s)
        gi = float((nd + 1 - 2 * (cum / cum[-1]).sum()) / nd)
        top = s[-max(1, int(round(0.1 * nd))):].sum(); bot = s[:int(round(0.4 * nd))].sum()
        pal = float(np.log((top + 1e-6) / (bot + 1e-6)))
    out["neg_gi"] = -gi; out["neg_pal"] = -pal
    T["t_nn_prc"] = time.perf_counter() - t0

    # ---- zero-cost NAS proxies and NTK condition number at initialisation
    t0 = time.perf_counter()
    init = model.init; init.eval()
    bi = rng.choice(len(y), min(64, len(y)), replace=False)
    xb = model._t(X[bi]); yb = torch.as_tensor(y[bi])
    params = [p for p in init.parameters()]
    loss = F.cross_entropy(init(xb), yb)
    g1 = torch.autograd.grad(loss, params, create_graph=True)
    out["neg_gradnorm"] = -float(sum(gg.norm().item() for gg in g1))
    out["neg_snip"] = -float(sum((gg * p).abs().sum().item() for gg, p in zip(g1, params)))
    gdot = sum((gg * gg.detach()).sum() for gg in g1)          # H g via grad of (g . stopgrad(g))
    Hg = torch.autograd.grad(gdot, params)
    out["neg_grasp"] = -float(sum((-(p.detach() * h)).sum().item() for p, h in zip(params, Hg)))
    # SynFlow: |theta| network, all-ones input, double precision
    import copy
    sf = copy.deepcopy(init).double()
    with torch.no_grad():
        for p in sf.parameters():
            p.abs_()
    R = sf(torch.ones((1,) + tuple(xb.shape[1:]), dtype=torch.float64)).sum()
    gs = torch.autograd.grad(R, list(sf.parameters()))
    syn = sum((g_ * p).abs().sum().item() for g_, p in zip(gs, sf.parameters()))
    out["neg_log_synflow"] = -float(np.log(syn + 1e-300))
    # NASWOT: binary ReLU codes
    codes = []
    with torch.no_grad():
        h = xb
        for mmod in init:
            h = mmod(h)
            if isinstance(mmod, nn.ReLU):
                codes.append((h.reshape(len(yb), -1) > 0).float())
    if codes:
        Cb = torch.cat(codes, 1)
        KH = Cb @ Cb.T + (1 - Cb) @ (1 - Cb).T
        out["neg_naswot"] = -float(torch.linalg.slogdet(KH.double())[1].item())
    else:
        out["neg_naswot"] = np.nan
    T["t_nn_nas"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    pdict = {k: v.detach() for k, v in init.named_parameters()}
    def f_one(p, x):
        return functional_call(init, p, (x.unsqueeze(0),)).sum()
    J = vmap(grad(f_one), in_dims=(None, 0))(pdict, xb)
    Jm = torch.cat([J[k].reshape(len(yb), -1) for k in J], 1).double()
    ev = torch.linalg.eigvalsh(Jm @ Jm.T).numpy()
    out["log_ntk_cond"] = float(np.log(ev.max() / max(ev.min(), 1e-12 * ev.max())))
    T["t_nn_ntk"] = time.perf_counter() - t0

    # ---- WAIC / PSIS-LOO on the read-out layer
    t0 = time.perf_counter()
    head = mods[wl[-1]]
    Wb = np.hstack([head.weight.detach().numpy(), head.bias.detach().numpy()[:, None]]).astype(np.float64)
    with torch.no_grad():
        Phi = []
        for i0 in range(0, len(y), 2048):
            h = model._t(X[i0:i0 + 2048])
            for mmod in mods[:wl[-1]]:
                h = mmod(h)
            Phi.append(h.reshape(len(h), -1).numpy())
    Phi = np.concatenate(Phi).astype(np.float64)
    wd = float(cfg.get("wd", 0.0))
    out.update(waic_psis(Phi, Wb, y, prior_prec=len(y) * wd if wd > 0 else 1.0))
    T["t_waic"] = time.perf_counter() - t0
    out.update(T)
    return out


# ---------------------------------------------------------------- entry point
def v15_measures(model, fit_fn, X, y, ds, fam, cfg, seed=0):
    out = {}

    def timed(name, f):
        t0 = time.perf_counter()
        try:
            out.update(f())
        except Exception as e:                       # record the failure, keep the other measures
            print(f"  v15 {name} failed: {e}", flush=True)
        out[f"t_{name}"] = time.perf_counter() - t0

    timed("boot632", lambda: bootstrap632(fit_fn, model, X, y, seed=seed))
    timed("fcmi", lambda: fcmi(fit_fn, model, X, y, seed=seed))
    timed("mixaug", lambda: mixup_aug(model, X, y, ds, seed=seed))
    if fam == "logreg":
        timed("waic", lambda: logreg_waic(model, X, y))
    if fam in ("mlp", "cnn", "mlp_fixedloss", "cnn_fixedloss"):
        t0 = time.perf_counter()
        try:
            out.update(_nn_measures(model, cfg, X, y, ds, seed=seed))
        except Exception as e:
            import traceback; traceback.print_exc()
            print(f"  v15 nn measures failed: {e}", flush=True)
        out["t_nn_v15"] = time.perf_counter() - t0
    return out
