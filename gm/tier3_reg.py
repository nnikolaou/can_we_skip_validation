"""Tier 3 coverage, regression: the squared-error counterparts of every measure that is defined for the regression
families but was not computed in gm.regression. Same datasets, families, configurations and training seeds
(GM_SEED; seeds 1-4 only for the stochastic families rf, gbm, mlp). Targets standardised; all errors are MSE.

Model-agnostic (every family)
  holdout10, cv_sub30      10% hold-out; 3-fold CV on a 30% subsample
  preq_err, preq_codelen   prequential MSE on blocks n/16, n/8, n/4, n/2, n; Gaussian code length (bits per point): each
                           block coded with N(prediction, s^2), s^2 = the MSE the previous model made on the block before it
                           (the first block with N(0, 1)): a plug-in prequential code with no use of the block's own labels
  lc_extrap                power-law extrapolation of the prequential learning curve to n
  mix_err                  MSE on mixup pairs (inputs and targets mixed with lambda ~ U(0.6, 0.9))
  aug_err                  MSE under 15% swap noise on the inputs
  mem_mean, mem_frac50,    six half-subset refits: per-point memorisation = out-of-subset minus in-subset squared error
  sub_out_err,             (mem_frac50: fraction with memorisation >= 0.5, i.e. half the target variance);
  value_negfrac,           mean out-of-subset MSE; data values = difference in subset utility (minus out-of-subset MSE)
  value_gini               with and without the point
Ridge: tic, hess_trace, hess_top_eig, eff_dim_z1, sum_fro (Gaussian likelihood, as for logistic regression).
MLP only (network measures with the Gaussian / squared loss in place of cross-entropy)
  log_prod_fro, stable_rank_sum, fisher_rao ((L+1)^2 E[((f - y) f)^2]), pacbayes_flat / pacbayes_mag_flat / log_sharpness
  (largest perturbation raising training MSE by at most 0.1 max(MSE, 0.05), as in gm.regression), grad_var, neg_gsnr,
  eff_dim_diagF (also used as dof, giving aic / aicc / bic), hess_trace, hess_top_eig, eff_dim_hutch, tic, ww_alpha,
  ww_alpha_hat, jacobian_norm, llc, zero-cost NAS proxies at initialisation (gradnorm, SNIP, GraSP with the squared loss;
  SynFlow, NASWOT), log_ntk_cond, excess complexity (glmc_dperp_ref with a ridge reference, glmc_dperp_self, glmc_dim)
Derived from the original run's columns: self_influence = gdf / n, dof_ratio, bic_gdf, sotl_mean.
Not defined for regression (need class labels): representation measures (rep_dbi, lgg_var, neg_gi, neg_pal), margins,
flip rates, NLL-based classification measures, f-CMI, V2 / consensus, bootstrap .632(+).
Output: results_reg_t3 (seed 0) or results_seeds2/reg_t3_s<seed>, one CSV per dataset x family (resumable).

Regression versions FIRST DEFINED in this study (NEW_REG; marked with a dagger in the regression tables). Every other
measure above is either a standard regression quantity or the direct instance, for the squared loss, of a definition
stated for a general loss in its source (e.g. Fisher-Rao norm, TIC, LLC, flatness, gradient statistics, NAS proxies).
  preq_codelen      Gaussian prequential code with the plug-in variance taken from the previous block's prediction error
  mix_err           mixup error with mixed targets (classification: error on mixed inputs against the original label)
  aug_err           squared error under swap noise (classification: error rate)
  mem_mean          memorisation as out-of-subset minus in-subset squared error (Feldman's definition uses correctness)
  mem_frac50        fraction of points with memorisation >= 0.5 target variances (classification: >= 0.5 in accuracy)
  glmc_dperp_ref,   excess complexity of the penultimate representation relative to a ridge reference / the network's
  glmc_dperp_self   own scalar predictions (defined for class-probability targets in the GLMC paper)
"""
NEW_REG = {"preq_codelen", "mix_err", "aug_err", "mem_mean", "mem_frac50", "glmc_dperp_ref", "glmc_dperp_self"}
import argparse, copy, math, os, time, zlib, traceback
import numpy as np
import pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from torch.func import functional_call, vmap, grad
from sklearn.model_selection import train_test_split, KFold
from sklearn.linear_model import Ridge

from . import regression as RG
from .generic import _lc_extrapolate
from .nn import _hill_alpha
from .v7_measures import glmc_dperp

torch.set_num_threads(1)
RFR_BLOCKS = [1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0]


def sq(a, b):
    return (np.asarray(a, float) - np.asarray(b, float)) ** 2


class _T:
    def __init__(self, out, name):
        self.out, self.name = out, name
    def __enter__(self):
        self.t = time.perf_counter()
    def __exit__(self, et, e, tb):
        self.out["t_" + self.name] = time.perf_counter() - self.t
        if et is not None:
            print(f"  {self.name} failed: {e}", flush=True)
        return True


def reg_generic(model, fit_fn, X, y, seed=0):
    n = len(y); out = {}; rng = np.random.RandomState(seed)
    with _T(out, "holdout10"):
        a, b = train_test_split(np.arange(n), test_size=0.1, random_state=seed)
        out["holdout10"] = float(sq(fit_fn(X[a], y[a]).predict_x(X[b]), y[b]).mean())
    with _T(out, "cv_sub30"):
        _, sub = train_test_split(np.arange(n), test_size=0.3, random_state=seed + 1)
        out["cv_sub30"] = float(np.mean([sq(fit_fn(X[sub][a], y[sub][a]).predict_x(X[sub][b]), y[sub][b]).mean()
                                         for a, b in KFold(3, shuffle=True, random_state=seed).split(sub)]))
    with _T(out, "prequential"):
        order = np.random.RandomState(seed).permutation(n)
        bounds = [max(int(round(f * n)), 8) for f in RFR_BLOCKS]; bounds[-1] = n
        bits = float(np.sum(0.5 * np.log2(2 * np.pi) + y[order[:bounds[0]]] ** 2 / (2 * np.log(2))))
        s2 = 1.0; errs, sizes, w, ok = [], [], [], True
        for a_, b_ in zip(bounds[:-1], bounds[1:]):
            tr, nx = order[:a_], order[a_:b_]
            try:                       # a block can be infeasible (k-NN with k above the prefix size), as in classification
                r2 = sq(fit_fn(X[tr], y[tr]).predict_x(X[nx]), y[nx])
            except Exception:
                ok = False; continue
            bits += float(np.sum(0.5 * np.log2(2 * np.pi * s2) + r2 / (2 * s2 * np.log(2))))
            errs.append(float(r2.mean())); sizes.append(a_); w.append(b_ - a_); s2 = max(errs[-1], 1e-3)
        out["preq_err"] = float(np.average(errs, weights=w)) if errs else np.nan
        out["preq_codelen"] = bits / n if ok else np.nan
        out["lc_extrap"] = _lc_extrapolate(sizes, errs, n) if len(errs) >= 3 else np.nan
    with _T(out, "mixaug"):
        r = np.random.RandomState(seed + 11); j = r.permutation(n); lam = r.uniform(0.6, 0.9, n)
        Xm = (lam[:, None] * X + (1 - lam[:, None]) * X[j]).astype(X.dtype)
        out["mix_err"] = float(sq(model.predict_x(Xm), lam * y + (1 - lam) * y[j]).mean())
        mask = r.rand(*X.shape) < 0.15; rows = r.randint(0, n, X.shape)
        Xa = np.where(mask, X[rows, np.arange(X.shape[1])[None, :]], X).astype(X.dtype)
        out["aug_err"] = float(sq(model.predict_x(Xa), y).mean())
    with _T(out, "memval"):
        K = 6; ins = np.zeros((K, n), bool); err = np.full((K, n), np.nan); util = np.full(K, np.nan)
        for k in range(K):
            S = np.random.RandomState(100 + k).permutation(n)[: n // 2]; ins[k, S] = True
            e = sq(fit_fn(X[S], y[S]).predict_x(X), y); err[k] = e; util[k] = -e[~ins[k]].mean()
        e_in = np.nansum(np.where(ins, err, 0), 0) / np.maximum(ins.sum(0), 1)
        e_out = np.nansum(np.where(~ins, err, 0), 0) / np.maximum((~ins).sum(0), 1)
        ok_pts = (ins.sum(0) > 0) & ((~ins).sum(0) > 0)
        mem = (e_out - e_in)[ok_pts]
        out["mem_mean"] = float(mem.mean()); out["mem_frac50"] = float(np.mean(mem >= 0.5))
        out["sub_out_err"] = float(e_out[(~ins).sum(0) > 0].mean())
        v = np.array([util[ins[:, i]].mean() - util[~ins[:, i]].mean() for i in np.where(ok_pts)[0]])
        out["value_negfrac"] = float(np.mean(v < 0))
        a = np.sort(np.abs(v)); m = len(a)
        out["value_gini"] = float((2 * np.arange(1, m + 1) - m - 1) @ a / (m * a.sum())) if m and a.sum() > 0 else np.nan
    return out


# ------------------------------------------------------------------ network measures (squared loss)
def _mse_net(net, X, y):
    with torch.no_grad():
        return F.mse_loss(net(X), y).item()


def _search(f, base, lo=1e-5, hi=2.0, iters=12):
    tol = 0.1 * max(base, 0.05)
    for _ in range(iters):
        mid = math.sqrt(lo * hi)
        if f(mid) - base <= tol:
            lo = mid
        else:
            hi = mid
    return lo


def reg_nn(model, cfg, X, y, seed=0, max_eval=1000):
    net = model.net; net.eval(); init = model.init; init.eval()
    out, T = {}, {}
    rng = np.random.RandomState(seed)
    idx = rng.choice(len(y), min(len(y), max_eval), replace=False)
    Xt = torch.as_tensor(X[idx]); yt = torch.as_tensor(y[idx]).view(-1, 1)
    n = len(y); params = list(net.parameters()); P = sum(p.numel() for p in params)
    Ws = [p.detach() for p in params if p.dim() > 1]; L = len(Ws)

    t0 = time.perf_counter()
    fro = np.array([w.pow(2).sum().item() for w in Ws]); spec = np.array([torch.linalg.matrix_norm(w, 2).item() ** 2 for w in Ws])
    out["log_prod_fro"] = float(np.log(fro).sum()); out["stable_rank_sum"] = float((fro / spec).sum())
    with torch.no_grad():
        f = net(Xt)
        out["fisher_rao"] = float((L + 1) ** 2 * (((f - yt) * f).sum(1) ** 2).mean().item())
    T["t_nn_norms_fr"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    base = _mse_net(net, Xt, yt)
    def gauss(mag):
        def f_(s):
            vals = []; g = torch.Generator().manual_seed(1)
            for _ in range(3):
                p2 = copy.deepcopy(net)
                with torch.no_grad():
                    for w in p2.parameters():
                        w.add_(torch.randn(w.shape, generator=g) * (s * (w.abs() + 1e-3) if mag else s))
                vals.append(_mse_net(p2, Xt, yt))
            return float(np.mean(vals))
        return f_
    for name, mag in (("pacbayes_flat", False), ("pacbayes_mag_flat", True)):
        s = _search(gauss(mag), base); out[name] = float(1.0 / s ** 2)
    def sharp(s, steps=8):
        p2 = copy.deepcopy(net); ref = [w.detach().clone() for w in p2.parameters()]
        for _ in range(steps):
            gs = torch.autograd.grad(F.mse_loss(p2(Xt), yt), list(p2.parameters()))
            with torch.no_grad():
                for w, g_, r in zip(p2.parameters(), gs, ref):
                    w.add_(s / 4 * g_.sign()); w.copy_(torch.max(torch.min(w, r + s), r - s))
        return _mse_net(p2, Xt, yt)
    out["log_sharpness"] = float(-2 * np.log(_search(sharp, base, hi=1.0, iters=10)))
    T["t_nn_flatness_sharpness"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    pdict = {k: v.detach() for k, v in net.named_parameters()}
    def loss_one(p, x, t):
        return 0.5 * ((functional_call(net, p, (x.unsqueeze(0),)) - t.unsqueeze(0)) ** 2).sum()
    gfn = vmap(grad(loss_one), in_dims=(None, 0, 0))
    s1 = {k: torch.zeros_like(v) for k, v in pdict.items()}; s2 = {k: torch.zeros_like(v) for k, v in pdict.items()}
    m = len(yt)
    for i in range(0, m, 128):
        gs = gfn(pdict, Xt[i:i + 128], yt[i:i + 128])
        for k in s1:
            s1[k] += gs[k].sum(0); s2[k] += (gs[k] ** 2).sum(0)
    g1 = torch.cat([s1[k].flatten() for k in s1]) / m; g2 = torch.cat([s2[k].flatten() for k in s2]) / m
    var = (g2 - g1 ** 2).clamp_min(1e-20)
    out["grad_var"] = float(var.sum().item()); out["neg_gsnr"] = -float((g1 ** 2 / var).mean().item())
    Fd = g2.numpy().astype(np.float64)
    out["eff_dim_diagF"] = float((n * Fd / (n * Fd + 1.0)).sum())
    with torch.no_grad():
        nll = 0.5 * ((net(Xt) - yt) ** 2).sum().item() * n / m
    loss = 0.5 * F.mse_loss(net(Xt), yt)
    gr = torch.autograd.grad(loss, params, create_graph=True)
    hd = torch.zeros(P); htr = []; gen = torch.Generator().manual_seed(seed)
    for _ in range(10):
        vs = [torch.randint(0, 2, p.shape, generator=gen).float() * 2 - 1 for p in params]
        hv = torch.autograd.grad(gr, params, grad_outputs=vs, retain_graph=True)
        prod = torch.cat([(v * h).flatten() for v, h in zip(vs, hv)]).detach(); hd += prod / 10; htr.append(prod.sum().item())
    out["hess_trace"] = float(np.mean(htr)); hdn = hd.clamp_min(0).numpy()
    out["tic"] = float(nll / n + (var.numpy() / (hdn + 1e-4)).sum() / n)
    v = [torch.randn(p.shape, generator=gen) for p in params]
    for _ in range(15):
        nv = math.sqrt(sum((a ** 2).sum().item() for a in v)); v = [a / nv for a in v]
        hv = torch.autograd.grad(gr, params, grad_outputs=v, retain_graph=True)
        eig = sum((a * b).sum().item() for a, b in zip(v, hv)); v = [h.detach() for h in hv]
    out["hess_top_eig"] = float(eig); out["eff_dim_hutch"] = float((hdn / (hdn + 1e-2)).sum())
    T["t_nn_grad_stats_tic_hessian"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    al = [a for a in (_hill_alpha(w) for w in Ws) if np.isfinite(a[0])]
    if al:
        out["ww_alpha"] = float(np.mean([a for a, _ in al])); out["ww_alpha_hat"] = float(np.mean([a * lm for a, lm in al]))
    Xg = Xt[:300].clone().requires_grad_(True)
    gx = torch.autograd.grad(net(Xg).sum(), Xg)[0]
    out["jacobian_norm"] = float(gx.norm(dim=1).mean().item())
    T["t_nn_ww_jac"] = time.perf_counter() - t0

    t0 = time.perf_counter()                       # local learning coefficient, squared loss (Gaussian likelihood)
    net2 = copy.deepcopy(net); Xl = torch.as_tensor(X[:2000]); yl = torch.as_tensor(y[:2000]).view(-1, 1)
    beta = 1.0 / np.log(n); w0 = [p.detach().clone() for p in net2.parameters()]
    with torch.no_grad():
        L0 = 0.5 * F.mse_loss(net2(Xl), yl).item()
    g = torch.Generator().manual_seed(seed); losses = []; eps, gamma = 1e-5, 1000.0
    for t in range(300):
        b = torch.randint(0, len(yl), (min(128, len(yl)),), generator=g)
        ls = 0.5 * F.mse_loss(net2(Xl[b]), yl[b]); gs = torch.autograd.grad(ls, list(net2.parameters()))
        with torch.no_grad():
            for p, g_, p0 in zip(net2.parameters(), gs, w0):
                p.add_(-0.5 * eps * (n * beta * g_ + gamma * (p - p0)) + math.sqrt(eps) * torch.randn(p.shape, generator=g))
        if t >= 100:
            losses.append(ls.item())
        if not np.isfinite(ls.item()):
            losses = [np.nan]; break
    out["llc"] = float(n * beta * (np.mean(losses) - L0))
    T["t_nn_llc"] = time.perf_counter() - t0

    t0 = time.perf_counter()                       # zero-cost proxies at initialisation
    bi = rng.choice(len(y), min(64, len(y)), replace=False)
    xb = torch.as_tensor(X[bi]); yb = torch.as_tensor(y[bi]).view(-1, 1)
    ip = list(init.parameters())
    g1_ = torch.autograd.grad(F.mse_loss(init(xb), yb), ip, create_graph=True)
    out["neg_gradnorm"] = -float(sum(gg.norm().item() for gg in g1_))
    out["neg_snip"] = -float(sum((gg * p).abs().sum().item() for gg, p in zip(g1_, ip)))
    Hg = torch.autograd.grad(sum((gg * gg.detach()).sum() for gg in g1_), ip)
    out["neg_grasp"] = -float(sum((-(p.detach() * h)).sum().item() for p, h in zip(ip, Hg)))
    sf = copy.deepcopy(init).double()
    with torch.no_grad():
        for p in sf.parameters():
            p.abs_()
    R = sf(torch.ones((1, X.shape[1]), dtype=torch.float64)).sum()
    gs = torch.autograd.grad(R, list(sf.parameters()))
    out["neg_log_synflow"] = -float(np.log(sum((g_ * p).abs().sum().item() for g_, p in zip(gs, sf.parameters())) + 1e-300))
    codes = []
    with torch.no_grad():
        h = xb
        for mm in init:
            h = mm(h)
            if isinstance(mm, nn.ReLU):
                codes.append((h > 0).float())
    Cb = torch.cat(codes, 1); KH = Cb @ Cb.T + (1 - Cb) @ (1 - Cb).T
    out["neg_naswot"] = -float(torch.linalg.slogdet(KH.double())[1].item())
    pd_ = {k: v.detach() for k, v in init.named_parameters()}
    J = vmap(grad(lambda p, x: functional_call(init, p, (x.unsqueeze(0),)).sum()), in_dims=(None, 0))(pd_, xb)
    Jm = torch.cat([J[k].reshape(len(xb), -1) for k in J], 1).double()
    ev = torch.linalg.eigvalsh(Jm @ Jm.T).numpy()
    out["log_ntk_cond"] = float(np.log(ev.max() / max(ev.min(), 1e-12 * ev.max())))
    T["t_nn_nas_ntk"] = time.perf_counter() - t0

    t0 = time.perf_counter()                       # excess complexity of the penultimate representation
    with torch.no_grad():
        Z = net[:-1](torch.as_tensor(X)).numpy().astype(float)
        fx = net(torch.as_tensor(X)).numpy().astype(float)
    ref = Ridge(alpha=1.0).fit(X, y).predict(X)[:, None]
    out["glmc_dperp_ref"] = glmc_dperp(Z, ref); out["glmc_dperp_self"] = glmc_dperp(Z, fx); out["glmc_dim"] = Z.shape[1]
    T["t_glmc"] = time.perf_counter() - t0
    for k, v_ in list(out.items()):
        if isinstance(v_, float) and not np.isfinite(v_):
            out[k] = np.nan
    out.update(T)
    return out


def ridge_extra(m, cfg, X, y):
    """Linear-model curvature measures of the main study for ridge regression (Gaussian likelihood, unit variance):
    Hessian of the summed squared loss H = Z1'Z1, ridge-regularised Hr; TIC = (NLL + tr(Hr^-1 J)) / n with J the outer
    product of per-point gradients; Hessian trace / top eigenvalue per point; effective dimension sum ev / (ev + 1)."""
    Z = m._fam._feat(cfg, X); n, p = Z.shape
    if p + 1 > 4000:
        return {}
    Z1 = np.hstack([Z, np.ones((n, 1))]); r = m.predict_x(X) - y
    H = Z1.T @ Z1; J = Z1.T @ (Z1 * (r ** 2)[:, None])
    Hr = H + np.diag(np.r_[np.full(p, cfg["alpha"]), 1e-6]); ev = np.clip(np.linalg.eigvalsh(H), 0, None)
    return dict(tic=float((0.5 * (r ** 2).sum() + np.trace(np.linalg.solve(Hr, J))) / n), hess_trace=float(ev.sum() / n),
                hess_top_eig=float(ev.max() / n), eff_dim_z1=float((ev / (ev + 1.0)).sum()), sum_fro=float((m.coef_ ** 2).sum()))


def info(train_mse, dof, n):
    aic = float(np.log(train_mse + 1e-12) + 2 * dof / n)
    return dict(aic=aic, aicc=float(aic + (2 * dof * (dof + 1) / (n * (n - dof - 1)) if n - dof - 1 > 0 else 1e6)),
                bic=float(np.log(train_mse + 1e-12) + dof * np.log(n) / n))


def run(dss, out_dir, fams):
    os.makedirs(out_dir, exist_ok=True)
    for ds in dss:
        X, y, Xte, yte = ds["Xtr"], ds["ytr"], ds["Xte"], ds["yte"]
        for fam in fams:
            path = os.path.join(out_dir, f"{ds['name']}__{fam.name}.csv")
            if os.path.exists(path):
                continue
            rng = np.random.RandomState(zlib.crc32(f"{ds['name']}|{fam.name}".encode()))
            rows = []
            src = os.path.join("results_reg" if RG.TSEED == 0 else f"results_seeds2/reg_s{RG.TSEED}", f"{ds['name']}__{fam.name}.csv")
            base = pd.read_csv(src).set_index("config_id") if os.path.exists(src) else None
            for ci, cfg in enumerate(fam.configs(ds, rng, 12)):
                t0 = time.time()
                try:
                    fit_fn = lambda Xa, ya, cfg=cfg: fam.fit(cfg, Xa, ya, ds)
                    m = fit_fn(X, y)
                    row = dict(dataset=ds["name"], family=fam.name, config_id=ci, seed=RG.TSEED,
                               test_err_check=float(sq(m.predict_x(Xte), yte).mean()))
                    row.update(reg_generic(m, fit_fn, X, y))
                    if fam.name == "ridge":
                        t_ = time.perf_counter(); row.update(ridge_extra(m, cfg, X, y)); row["t_ridge_extra"] = time.perf_counter() - t_
                    if fam.name == "mlp":
                        try:
                            row.update(reg_nn(m, cfg, X, y))
                            tr = float(sq(m.predict_x(X), y).mean())
                            if np.isfinite(row.get("eff_dim_diagF", np.nan)):
                                row["dof"] = row["eff_dim_diagF"]; row.update(info(tr, row["dof"], len(y)))
                        except Exception as e:
                            traceback.print_exc(); print("  reg_nn failed", e, flush=True)
                    n = len(y)
                    if base is not None and ci in base.index:      # quantities derived from the original run's columns
                        b = base.loc[ci]
                        if "gdf" in b and np.isfinite(b["gdf"]):
                            row["self_influence"] = float(b["gdf"] / n)
                            row["bic_gdf"] = float(np.log(b["train_err"] + 1e-12) + b["gdf"] * np.log(n) / n)
                        d_ = row.get("dof", b["dof"] if "dof" in b else np.nan)
                        row["dof_ratio"] = float(d_ / n) if np.isfinite(d_) else np.nan
                        if "sotl" in b and np.isfinite(b["sotl"]):
                            T_ = cfg.get("epochs", cfg.get("n_estimators"))
                            if T_:
                                row["sotl_mean"] = float(b["sotl"] / T_)
                    row["t_t3_total"] = time.time() - t0
                    rows.append(row)
                    print(f"[{ds['name']}/{fam.name}/s{RG.TSEED}] cfg {ci} ({row['t_t3_total']:.1f}s)", flush=True)
                except Exception as e:
                    print(f"[{ds['name']}/{fam.name}] cfg {ci} FAILED: {e}", flush=True); traceback.print_exc()
            pd.DataFrame(rows).to_csv(path, index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--shard", default="0/1"); ap.add_argument("--datasets", default=None)
    ap.add_argument("--families", default=None); a = ap.parse_args()
    S = RG.TSEED
    fams = [f for f in RG.FAMILIES if S == 0 or f.name in ("rf", "gbm", "mlp")]
    if a.families:
        fams = [f for f in fams if f.name in a.families.split(",")]
    out = "results_reg_t3" if S == 0 else f"results_seeds2/reg_t3_s{S}"
    dss = RG.reg_datasets()
    if a.datasets:
        dss = [d for d in dss if d["name"] in a.datasets.split(",")]
    i, k = map(int, a.shard.split("/")); dss = dss[i::k]
    run(dss, out, fams)
