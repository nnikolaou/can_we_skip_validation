"""Neural-network families (MLP, CNN) and the deep-learning generalization measures.

Implements the measure set of Jiang et al. 2020 ("Fantastic generalization measures") plus
Laplace evidence, TIC, GSNR, WeightWatcher-style alpha, Fisher-Rao norm and representation DBI.
"""
import copy, math, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call, vmap, grad
from sklearn.metrics import davies_bouldin_score

torch.set_num_threads(1)
DEV = "cpu"


# ------------------------------------------------------------------ architectures
def make_mlp(d, C, width, depth, dropout):
    layers, h = [], d
    for _ in range(depth):
        layers += [nn.Linear(h, width), nn.ReLU()] + ([nn.Dropout(dropout)] if dropout > 0 else [])
        h = width
    layers += [nn.Linear(h, C)]
    return nn.Sequential(*layers)


def make_cnn(img_shape, C, channels, n_conv, dropout):
    c, H, W = img_shape
    layers, cin = [], c
    for i in range(n_conv):
        layers += [nn.Conv2d(cin, channels * (2 ** i), 3, padding=1), nn.ReLU()]
        if H >= 8:
            layers += [nn.MaxPool2d(2)]; H //= 2; W //= 2
        cin = channels * (2 ** i)
    layers += [nn.Flatten()] + ([nn.Dropout(dropout)] if dropout > 0 else []) + [nn.Linear(cin * H * W, C)]
    return nn.Sequential(*layers)


class TorchModel:
    """sklearn-like wrapper so the generic measures can call predict / predict_proba."""

    def __init__(self, net, img_shape=None):
        self.net, self.img_shape = net, img_shape

    def _t(self, X):
        T = torch.as_tensor(X, dtype=torch.float32)
        return T.view(len(T), *self.img_shape) if self.img_shape else T

    @torch.no_grad()
    def logits(self, X, bs=4096):
        self.net.eval()
        return torch.cat([self.net(self._t(X[i:i + bs])) for i in range(0, len(X), bs)]).numpy()

    def predict_proba(self, X):
        L = self.logits(X); L -= L.max(1, keepdims=True); P = np.exp(L); return P / P.sum(1, keepdims=True)

    def predict(self, X):
        return self.logits(X).argmax(1)


def train(cfg, X, y, ds, seed=0, record=True):
    torch.manual_seed(seed); np.random.seed(seed)
    C = int(ds["n_classes"])
    if cfg["arch"] == "cnn":
        net = make_cnn(ds["img_shape"], C, cfg["width"], cfg["depth"], cfg["dropout"])
        shape = ds["img_shape"]
    else:
        net = make_mlp(X.shape[1], C, cfg["width"], cfg["depth"], cfg["dropout"])
        shape = None
    init = copy.deepcopy(net)
    opt = torch.optim.SGD(net.parameters(), lr=cfg["lr"], momentum=0.9, weight_decay=cfg["wd"])
    Xt = torch.as_tensor(X, dtype=torch.float32)
    if shape: Xt = Xt.view(len(Xt), *shape)
    yt = torch.as_tensor(y)
    n, bs = len(y), cfg["batch"]
    n_ep = cfg.get("max_epochs", cfg.get("epochs"))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, n_ep)
    curve = []
    g = torch.Generator().manual_seed(seed)
    for ep in range(n_ep):
        net.train(); perm = torch.randperm(n, generator=g); tot = 0.0
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            loss = F.cross_entropy(net(Xt[b]), yt[b])
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(b)
        sched.step()
        curve.append(tot / n)
        if not np.isfinite(curve[-1]):
            break
        if cfg.get("target_loss") is not None and curve[-1] <= cfg["target_loss"]:
            break                                   # fixed-training-loss stopping criterion
    m = TorchModel(net, shape)
    m.init, m.curve = init, curve
    return m


# ------------------------------------------------------------------ helpers
def _weights(net):
    """Weight matrices (conv kernels reshaped to out x in*k*k), excluding biases."""
    return [p.detach().reshape(p.shape[0], -1) for n_, p in net.named_parameters() if p.dim() > 1]


def _err(net, X, y):
    with torch.no_grad():
        return (net(X).argmax(1) != y).float().mean().item()


def _flatness_search(net, X, y, base_err, perturb, lo=1e-5, hi=2.0, iters=12, target=0.1):
    """Largest scale s such that err(perturb(net, s)) - base_err <= target (bisection in log space)."""
    for _ in range(iters):
        mid = math.sqrt(lo * hi)
        e = perturb(net, mid)
        if e - base_err <= target:
            lo = mid
        else:
            hi = mid
    return lo


def _gauss_perturb(magnitude_aware, draws=3, seed=0):
    def f(net, X, y, s):
        errs = []
        gen = torch.Generator().manual_seed(seed)
        for _ in range(draws):
            p = copy.deepcopy(net)
            with torch.no_grad():
                for w in p.parameters():
                    scale = s * (w.abs() + 1e-3) if magnitude_aware else s
                    w.add_(torch.randn(w.shape, generator=gen) * scale)
            errs.append(_err(p, X, y))
        return float(np.mean(errs))
    return f


def _sharp_perturb(steps=8):
    """Worst-case (adversarial) weight perturbation inside an L_inf box of radius s (projected ascent)."""
    def f(net, X, y, s):
        p = copy.deepcopy(net); p.eval()
        ref = [w.detach().clone() for w in p.parameters()]
        for _ in range(steps):
            loss = F.cross_entropy(p(X), y)
            gs = torch.autograd.grad(loss, list(p.parameters()))
            with torch.no_grad():
                for w, g_, r in zip(p.parameters(), gs, ref):
                    w.add_(s / 4 * g_.sign())
                    w.copy_(torch.max(torch.min(w, r + s), r - s))
        return _err(p, X, y)
    return f


def _hill_alpha(W):
    ev = np.sort(np.linalg.svd(W.numpy(), compute_uv=False) ** 2)[::-1]
    if len(ev) < 10:
        return np.nan, np.nan
    k = max(5, len(ev) // 2)
    top = ev[:k]
    alpha = 1 + k / np.sum(np.log(top / top[-1] + 1e-12) + 1e-12)
    return float(alpha), float(np.log10(ev[0]))


def llc(model, X, y, seed=0, steps=300, burn=100, eps=1e-5, gamma=1000.0, batch=128, max_n=2000):
    """Local learning coefficient (Lau et al. 2023) by localized SGLD at inverse temperature 1/log n."""
    net = copy.deepcopy(model.net); net.eval()
    Xt = model._t(X[:max_n]); yt = torch.as_tensor(y[:max_n]); n = len(y)
    beta = 1.0 / np.log(n)
    w0 = [p.detach().clone() for p in net.parameters()]
    with torch.no_grad():
        L0 = F.cross_entropy(net(Xt), yt).item()
    gen = torch.Generator().manual_seed(seed); losses = []
    for t in range(steps):
        b = torch.randint(0, len(yt), (min(batch, len(yt)),), generator=gen)
        loss = F.cross_entropy(net(Xt[b]), yt[b])
        gs = torch.autograd.grad(loss, list(net.parameters()))
        with torch.no_grad():
            for p, g_, p0 in zip(net.parameters(), gs, w0):
                p.add_(-0.5 * eps * (n * beta * g_ + gamma * (p - p0)) + math.sqrt(eps) * torch.randn(p.shape, generator=gen))
        if t >= burn:
            losses.append(loss.item())
        if not np.isfinite(loss.item()):
            return np.nan
    return float(n * beta * (np.mean(losses) - L0))


def nn_specific(model, cfg, X, y, ds, max_eval=1000, seed=0):
    net = model.net; net.eval()
    rng = np.random.RandomState(seed)
    idx = rng.choice(len(y), min(len(y), max_eval), replace=False)
    Xt = model._t(X[idx]); yt = torch.as_tensor(y[idx])
    n = len(y)
    params = [p for p in net.parameters()]
    P = sum(p.numel() for p in params)
    Ws = _weights(net); W0 = _weights(model.init)
    L = len(Ws)
    out = {"param_count": P}
    _T = {}

    _cur, _t0 = 't_nn_norms', time.perf_counter()
    # ---- norms
    fro = np.array([w.pow(2).sum().item() for w in Ws])
    spec = np.array([torch.linalg.matrix_norm(w, 2).item() ** 2 for w in Ws])
    l21 = np.array([w.norm(dim=0).sum().item() for w in Ws])   # ||W^T||_{2,1}: column-wise
    out["sum_fro"] = float(fro.sum())
    out["log_prod_fro"] = float(np.log(fro).sum())
    out["log_prod_spec"] = float(np.log(spec).sum())
    out["log_spec_complexity"] = float(0.5 * np.log(spec).sum() + 1.5 * np.log(np.sum((l21 / np.sqrt(spec)) ** (2 / 3))))
    out["stable_rank_sum"] = float((fro / spec).sum())
    out["dist_init"] = float(math.sqrt(sum(((a - b) ** 2).sum().item() for a, b in
                                           zip(net.parameters(), model.init.parameters()))))
    sq = copy.deepcopy(net)
    with torch.no_grad():
        for p in sq.parameters(): p.pow_(2)
        sq.eval()
        ones = torch.ones(1, *Xt.shape[1:])
        out["log_path_norm"] = float(np.log(sq(ones).sum().item() + 1e-12))

    _T[_cur] = time.perf_counter() - _t0
    _cur, _t0 = 't_nn_margins_fisher_rao', time.perf_counter()
    # ---- margins (on logits)
    with torch.no_grad():
        logits = net(Xt)
    tl = logits[torch.arange(len(yt)), yt]
    oth = logits.clone(); oth[torch.arange(len(yt)), yt] = -1e9
    marg = (tl - oth.max(1).values).numpy()
    g10 = max(float(np.percentile(marg, 10)), 1e-2)
    out["log_spec_complexity_over_margin"] = out["log_spec_complexity"] - 2 * np.log(g10)
    out["log_prod_spec_over_margin"] = out["log_prod_spec"] - 2 * np.log(g10)
    out["log_fro_over_margin"] = float(np.log(out["sum_fro"]) - 2 * np.log(g10))
    out["log_path_over_margin"] = out["log_path_norm"] - 2 * np.log(g10)
    # Fisher-Rao norm (Liang et al.): (L+1)^2 E[<dl/df, f>^2]
    with torch.no_grad():
        Pr = logits.softmax(1); Y1 = F.one_hot(yt, Pr.shape[1]).float()
        out["fisher_rao"] = float((L + 1) ** 2 * (((Pr - Y1) * logits).sum(1) ** 2).mean().item())

    _T[_cur] = time.perf_counter() - _t0
    _cur, _t0 = 't_nn_flatness_sharpness', time.perf_counter()
    # ---- flatness / sharpness
    base = _err(net, Xt, yt)
    for name, pert in [("pacbayes_flat", _gauss_perturb(False)), ("pacbayes_mag_flat", _gauss_perturb(True))]:
        s = _flatness_search(net, Xt, yt, base, lambda nn_, s_: pert(nn_, Xt, yt, s_))
        out[name] = float(1.0 / s ** 2)
        out["log_" + name] = float(-2 * np.log(s))
    sp = _sharp_perturb()
    s = _flatness_search(net, Xt, yt, base, lambda nn_, s_: sp(nn_, Xt, yt, s_), hi=1.0, iters=10)
    out["log_sharpness"] = float(-2 * np.log(s))

    _T[_cur] = time.perf_counter() - _t0
    _cur, _t0 = 't_nn_grad_stats_laplace_tic_hessian', time.perf_counter()
    # ---- per-sample gradients: GSNR, gradient variance, diagonal Fisher (Laplace, TIC, eff-dim)
    pdict = {k: v.detach() for k, v in net.named_parameters()}
    def loss_one(p, x, t):
        return F.cross_entropy(functional_call(net, p, (x.unsqueeze(0),)), t.unsqueeze(0))
    gfn = vmap(grad(loss_one), in_dims=(None, 0, 0))
    s1 = {k: torch.zeros_like(v) for k, v in pdict.items()}; s2 = {k: torch.zeros_like(v) for k, v in pdict.items()}
    m = len(yt)
    for i in range(0, m, 128):
        gs = gfn(pdict, Xt[i:i + 128], yt[i:i + 128])
        for k in s1:
            s1[k] += gs[k].sum(0); s2[k] += (gs[k] ** 2).sum(0)
    g1 = torch.cat([s1[k].flatten() for k in s1]) / m
    g2 = torch.cat([s2[k].flatten() for k in s2]) / m
    var = (g2 - g1 ** 2).clamp_min(1e-20)
    out["grad_var"] = float(var.sum().item())
    out["neg_gsnr"] = -float((g1 ** 2 / var).mean().item())
    Fd = g2.numpy().astype(np.float64)                       # diagonal empirical Fisher (per-sample)
    theta = torch.cat([p.detach().flatten() for p in params]).numpy().astype(np.float64)
    with torch.no_grad():
        nll = F.cross_entropy(net(Xt), yt, reduction="sum").item() * n / m
    best = -np.inf
    for lam in 10.0 ** np.arange(-3, 4):                     # prior precision chosen by evidence (train only)
        lml = -nll - 0.5 * lam * (theta ** 2).sum() - 0.5 * np.log(n * Fd + lam).sum() + 0.5 * len(theta) * np.log(lam)
        best = max(best, lml)
    out["neg_laplace_logml"] = float(-best / n)
    out["eff_dim_diagF"] = float((n * Fd / (n * Fd + 1.0)).sum())
    # Hutchinson diagonal of the Hessian, then TIC = tr(H^-1 Cov(g)) (diagonal approximation)
    loss = F.cross_entropy(net(Xt), yt)
    gr = torch.autograd.grad(loss, params, create_graph=True)
    hd = torch.zeros(P); htr = []
    gen = torch.Generator().manual_seed(seed)
    for _ in range(10):
        vs = [torch.randint(0, 2, p.shape, generator=gen).float() * 2 - 1 for p in params]
        hv = torch.autograd.grad(gr, params, grad_outputs=vs, retain_graph=True)
        prod = torch.cat([(v * h).flatten() for v, h in zip(vs, hv)]).detach()
        hd += prod / 10; htr.append(prod.sum().item())
    out["hess_trace"] = float(np.mean(htr))
    hdn = hd.clamp_min(0).numpy()
    out["tic"] = float(nll / n + (var.numpy() / (hdn + 1e-4)).sum() / n)
    # top Hessian eigenvalue (power iteration)
    v = [torch.randn(p.shape, generator=gen) for p in params]
    for _ in range(15):
        nv = math.sqrt(sum((a ** 2).sum().item() for a in v)); v = [a / nv for a in v]
        hv = torch.autograd.grad(gr, params, grad_outputs=v, retain_graph=True)
        eig = sum((a * b).sum().item() for a, b in zip(v, hv)); v = [h.detach() for h in hv]
    out["hess_top_eig"] = float(eig)
    out["eff_dim_hutch"] = float((hdn / (hdn + 1e-2)).sum())

    _T[_cur] = time.perf_counter() - _t0
    _cur, _t0 = 't_nn_ww_alpha', time.perf_counter()
    # ---- WeightWatcher-style heavy-tail alpha
    al = [_hill_alpha(w) for w in Ws]
    al = [(a, lm) for a, lm in al if np.isfinite(a)]
    if al:
        out["ww_alpha"] = float(np.mean([a for a, _ in al]))
        out["ww_alpha_hat"] = float(np.mean([a * lm for a, lm in al]))

    _T[_cur] = time.perf_counter() - _t0
    _cur, _t0 = 't_nn_rep_dbi', time.perf_counter()
    # ---- representation consistency (penultimate layer DBI)
    with torch.no_grad():
        feats = net[:-1](Xt).reshape(len(yt), -1).numpy()
    try:
        out["rep_dbi"] = float(davies_bouldin_score(feats, yt.numpy())) if len(np.unique(yt.numpy())) > 1 else np.nan
    except Exception:
        out["rep_dbi"] = np.nan

    _T[_cur] = time.perf_counter() - _t0
    _cur, _t0 = 't_nn_jacobian_norm', time.perf_counter()
    # ---- input-output Jacobian norm (Novak et al.)
    Xg = Xt[:300].clone().requires_grad_(True)
    pr = net(Xg).softmax(1)
    jn = 0.0
    for c in range(pr.shape[1]):
        gc = torch.autograd.grad(pr[:, c].sum(), Xg, retain_graph=True)[0]
        jn += (gc.reshape(len(Xg), -1) ** 2).sum(1)
    out["jacobian_norm"] = float(jn.sqrt().mean().item())

    _T[_cur] = time.perf_counter() - _t0
    _cur, _t0 = 't_nn_training_dynamics', time.perf_counter()
    # ---- training dynamics
    curve = np.array(model.curve)
    out["sotl"] = float(curve.sum())
    out["sotl_mean"] = float(curve.mean())
    below = np.where(curve < 0.1)[0]
    out["steps_to_ce01"] = float(below[0] + 1 if len(below) else 2 * len(curve))
    for k_, v_ in list(out.items()):
        if isinstance(v_, float) and not np.isfinite(v_):
            out[k_] = np.nan
    _T[_cur] = time.perf_counter() - _t0
    _t0 = time.perf_counter(); out['llc'] = llc(model, X, y, seed=seed); _T['t_nn_llc'] = time.perf_counter() - _t0
    out.update(_T)
    return out


class NNFamily:
    def __init__(self, arch):
        self.arch = arch
        self.name = arch
        if arch == "cnn_fixedloss":            # v6: replay the fixed-epoch CNN configurations, train to a fixed loss
            self.replay_family = "cnn"

    def configs(self, ds, rng, k=None):
        from .classical import NCFG
        k = k or NCFG
        if self.arch == "mlp":
            grid = dict(width=[32, 128, 512], depth=[1, 2, 3], lr=[0.01, 0.05], batch=[32, 128],
                        wd=[0.0, 5e-4], dropout=[0.0, 0.3], epochs=[10, 40, 120])
        elif self.arch == "mlp_fixedloss":   # every network trained to the same training loss (Jiang et al. 2020)
            grid = dict(width=[32, 128, 512], depth=[1, 2, 3], lr=[0.01, 0.05], batch=[32, 128],
                        wd=[0.0, 5e-4], dropout=[0.0, 0.3], max_epochs=[300], target_loss=[0.05])
        else:
            grid = dict(width=[8, 16, 32], depth=[1, 2], lr=[0.01, 0.05], batch=[32, 128],
                        wd=[0.0, 5e-4], dropout=[0.0, 0.3], epochs=[10, 30, 80])
        from .classical import _sample
        cs = _sample(grid, k, rng)
        for c in cs: c["arch"] = "mlp" if self.arch == "mlp_fixedloss" else self.arch
        return cs

    def fit(self, cfg, X, y, ds):
        if self.arch == "cnn_fixedloss":
            cfg = {k: v for k, v in cfg.items() if k != "epochs"}
            cfg.update(arch="cnn", max_epochs=150, target_loss=0.05)
        return train(cfg, X, y, ds, seed=ds.get("seed", 0))

    def specific(self, model, cfg, X, y, ds):
        out = nn_specific(model, cfg, X, y, ds)
        return out, out.get("eff_dim_diagF", np.nan), True
