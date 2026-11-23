"""Run datasets x families x configs -> one CSV row per trained model.

Usage:
  python -m gm.run [--collection original|pmlb|noise|fixedloss] [--mode full|old|addon]
                   [--datasets a,b] [--families logreg,mlp] [--seed 0] [--replay DIR] [--shard i/k] [--out DIR]

Modes
  old   : the measures of the original study (v1)
  full  : v1 measures + v2 extensions (cheap resampling baselines, prequential code length, learning-curve
          extrapolation, GDF, LLC for networks), per-measure timing and error on a covariate-shifted test set
  addon : only the v2 extensions and shifted-test error (use with --replay to extend an earlier run)
"""
import argparse, ast, os, re, time, traceback, zlib
import numpy as np
import pandas as pd

from .data import all_datasets, registry, registry_v3, registry_v5, registry_v6
from .classical import FAMILIES
from .nn import NNFamily
from .generic import generic_measures, extra_measures, nll_sum

NN_FAMS = ("mlp", "cnn", "mlp_fixedloss", "cnn_fixedloss")


def families_for(ds, fam_filter=None):
    fams = list(FAMILIES) + [NNFamily("mlp")]
    if ds["kind"] == "image":
        fams.append(NNFamily("cnn"))
    if fam_filter and "mlp_fixedloss" in fam_filter:
        fams.append(NNFamily("mlp_fixedloss"))
    if fam_filter and "cnn_fixedloss" in fam_filter and ds["kind"] == "image":
        fams.append(NNFamily("cnn_fixedloss"))
    return [f for f in fams if not fam_filter or f.name in fam_filter]


FRACS = [1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0]


def fidelity_measures(model, fit_fn, X, y, ds, fam_name):
    """Extension 1: cheap statistics (timed) and a timed learning curve on a fixed 80/20 split, so that
    successive halving, Hyperband-style brackets and learning-curve early stopping can be simulated."""
    from .generic import _strat_split
    has_proba = fam_name not in ("svm", "krr")
    out = generic_measures(model, fit_fn, X, y, ds["n_classes"], dof=None, has_proba=has_proba, do_cv=False, do_rand=False)
    tr, va = _strat_split(y, 0.2, 0)
    order = tr[np.argsort(np.random.RandomState(1).rand(len(tr)))]
    for f in FRACS:
        k = max(int(round(f * len(order))), 8); sub = order[:k]
        t = time.time()
        try:
            out[f"ho_f{k}"] = np.nan
            out[f"lc_err_{f:.4f}"] = float(np.mean(fit_fn(X[sub], y[sub]).predict(X[va]) != y[va]))
            out[f"lc_n_{f:.4f}"] = k
        except Exception:
            out[f"lc_err_{f:.4f}"] = np.nan
        out[f"lc_t_{f:.4f}"] = time.time() - t
        out.pop(f"ho_f{k}", None)
    return out


def fidelity2_measures(model, fit_fn, X, y, ds, fam_name):
    """v6 item 5: the timed learning curve of fidelity mode plus cheap training-data statistics of every rung model
    (training error, NLL and mean margin on its own training subset, flip rate under input noise), so that
    measure-augmented promotion rules for successive halving can be simulated."""
    from .generic import _strat_split
    has_proba = fam_name not in ("svm", "krr")
    out = {"t_train_full": np.nan}
    tr, va = _strat_split(y, 0.2, 0)
    order = tr[np.argsort(np.random.RandomState(1).rand(len(tr)))]
    rng = np.random.RandomState(5)
    for f in FRACS:
        k = max(int(round(f * len(order))), 8); sub = order[:k]
        t = time.time()
        try:
            m = fit_fn(X[sub], y[sub]); out[f"lc_t_{f:.4f}"] = time.time() - t
            out[f"lc_err_{f:.4f}"] = float(np.mean(m.predict(X[va]) != y[va])); out[f"lc_n_{f:.4f}"] = k
            t = time.time()
            Xs, ys = X[sub], y[sub]; pred = m.predict(Xs)
            out[f"lc_tr_{f:.4f}"] = float(np.mean(pred != ys))
            S = m.predict_proba(Xs) if has_proba else m.scores(Xs)
            S = np.asarray(S, float)
            if S.shape[1] == ds["n_classes"] or not hasattr(m, "classes_"):
                cols = np.arange(S.shape[1])
            else:
                cols = np.asarray(m.classes_, int)
            full = np.full((len(ys), ds["n_classes"]), -1e9 if not has_proba else 0.0); full[:, cols] = S
            true = full[np.arange(len(ys)), ys]; other = full.copy(); other[np.arange(len(ys)), ys] = -np.inf
            out[f"lc_margin_{f:.4f}"] = float(-(true - other.max(1)).mean())
            if has_proba:
                out[f"lc_nll_{f:.4f}"] = float(-np.log(np.clip(true, 1e-6, 1)).mean())
            Xn = (Xs + 0.3 * rng.randn(*Xs.shape)).astype(Xs.dtype)
            out[f"lc_flip_{f:.4f}"] = float(np.mean(m.predict(Xn) != pred))
            out[f"lc_ts_{f:.4f}"] = time.time() - t
        except Exception:
            out[f"lc_err_{f:.4f}"] = np.nan; out[f"lc_t_{f:.4f}"] = time.time() - t
    return out


def run_dataset(ds, fam_filter=None, out_dir="results", replay=None, mode="old", seed=0):
    os.makedirs(out_dir, exist_ok=True)
    ds["n_classes"] = int(max(ds["ytr"].max(), ds["yte"].max())) + 1
    ds["seed"] = seed
    X, y, Xte, yte = ds["Xtr"], ds["ytr"], ds["Xte"], ds["yte"]
    if mode == "v9":   # v9: candidates trained ONCE on the 80% part of the 20% hold-out split (no-refit regime)
        from .generic import _strat_split
        tr, va = _strat_split(y, 0.2, 0); Xva, yva = X[va], y[va]; X, y = X[tr], y[tr]
    for fam in families_for(ds, fam_filter):
        path = os.path.join(out_dir, f"{ds['name']}__{fam.name}.csv")
        if os.path.exists(path):
            continue
        rng = np.random.RandomState(zlib.crc32(f"{ds['name']}|{fam.name}".encode()))  # deterministic across runs
        part = path + ".partial"
        rows = pd.read_csv(part).to_dict("records") if os.path.exists(part) and os.path.getsize(part) > 5 else []
        done = {r["config_id"] for r in rows}
        is_nn = fam.name in NN_FAMS
        cfgs = fam.configs(ds, rng)
        rp = os.path.join(replay, f"{ds.get('replay_name', ds['name'])}__{getattr(fam, 'replay_family', fam.name)}.csv") if replay else None
        if rp and os.path.exists(rp):          # re-use the exact configurations of a previous run
            cfgs = [ast.literal_eval(re.sub(r"np\.\w+\(([^)]*)\)", r"\1", c)) for c in pd.read_csv(rp).sort_values("config_id").config]
        elif replay and mode == "addon":
            continue
        for ci, cfg in enumerate(cfgs):
            if ci in done:
                continue
            t0 = time.time()
            try:
                fit_fn = lambda Xa, ya, cfg=cfg: fam.fit(cfg, Xa, ya, ds)
                model = fit_fn(X, y)
                t_train = time.time() - t0
                row = dict(dataset=ds["name"], family=fam.name, config_id=ci, config=str(cfg), seed=seed,
                           t_train=t_train)
                row["test_err"] = float(np.mean(model.predict(Xte) != yte))
                if "Xsh" in ds:
                    row["test_err_shift"] = float(np.mean(model.predict(ds["Xsh"]) != ds["ysh"]))
                if mode == "probe":
                    from .probe import probe_measures
                    hp = fam.name not in ("svm", "krr")
                    row.update(probe_measures(model, fit_fn, X, y, Xte, yte, ds["n_classes"], hp, k=3 if is_nn else 5))
                if mode == "v8":
                    from .v8_measures import v8_measures
                    row["train_err"] = float(np.mean(model.predict(X) != y))
                    row.update(v8_measures(model, fit_fn, X, y, ds, fam.name))
                if mode == "v9":
                    spec, dof, has_proba = fam.specific(model, cfg, X, y, ds)
                    row.update(generic_measures(model, fit_fn, X, y, ds["n_classes"], dof=dof, has_proba=has_proba, do_cv=False,
                                                do_rand=True, seed=0))
                    row.update({k: v for k, v in spec.items() if k in ("param_count",)})
                    row["holdout20"] = float(np.mean(model.predict(Xva) != yva)); row["n_val"] = int(len(yva))
                    if has_proba:
                        P = model.predict_proba(Xva); cls = getattr(model, "classes_", None)
                        if cls is not None and P.shape[1] != ds["n_classes"]:
                            F = np.full((len(yva), ds["n_classes"]), 1e-6); F[:, np.asarray(cls, int)] = P; P = F
                        row["holdout20_nll"] = float(-np.log(np.clip(P[np.arange(len(yva)), yva], 1e-6, 1)).mean())
                if mode == "v16":
                    from .v16_measures import v16_measures
                    row["train_err"] = float(np.mean(model.predict(X) != y))
                    row.update(v16_measures(model, fit_fn, X, y, ds, fam.name, seed=0))
                if mode == "v15":
                    from .v15_measures import v15_measures
                    row["train_err"] = float(np.mean(model.predict(X) != y))
                    row.update(v15_measures(model, fit_fn, X, y, ds, fam.name, cfg, seed=0))
                if mode == "v7":
                    from .v7_measures import v7_measures
                    row["train_err"] = float(np.mean(model.predict(X) != y))
                    row.update(v7_measures(model, fit_fn, X, y, ds, fam.name))
                if mode == "fidelity2":
                    row.update(fidelity2_measures(model, fit_fn, X, y, ds, fam.name))
                if mode == "fidelity":
                    row.update(fidelity_measures(model, fit_fn, X, y, ds, fam.name))
                if mode == "poison":
                    from .poison import poison_measures
                    spec, dof, has_proba = fam.specific(model, cfg, X, y, ds)
                    row.update(generic_measures(model, fit_fn, X, y, ds["n_classes"], dof=dof, has_proba=has_proba,
                                                cv_k=3 if is_nn else 5, seed=0, do_rand=True))
                    row.update({k: v for k, v in spec.items() if k in ("param_count", "oob_err", "loo_err", "n_leaves", "sv_frac", "neg_logml")})
                    row.update(poison_measures(model, fit_fn, X, y, ds, fam.name, ds["n_classes"]))
                    row["attack"] = ds["attack"]
                if mode in ("old", "full"):
                    t1 = time.time()
                    spec, dof, has_proba = fam.specific(model, cfg, X, y, ds)
                    row["t_specific"] = time.time() - t1
                    if has_proba:
                        P = model.predict_proba(Xte)
                        row["test_nll"] = float(-np.log(np.clip(P[np.arange(len(yte)), yte], 1e-6, 1)).mean())
                    gen = generic_measures(model, fit_fn, X, y, ds["n_classes"], dof=dof, has_proba=has_proba,
                                           cv_k=3 if is_nn else 5, seed=0, do_rand=fam.name != "mlp_fixedloss")
                    row.update(gen); row.update(spec)
                    row["gen_gap"] = row["test_err"] - row["train_err"]
                elif mode not in ("v9", "poison", "v15", "v16"):
                    has_proba = hasattr(model, "predict_proba") and fam.name not in ("svm", "krr")
                    row["train_err"] = float(np.mean(model.predict(X) != y))
                if mode in ("full", "addon"):
                    nll = nll_sum(model.predict_proba(X), y) if has_proba else None
                    row.update(extra_measures(model, fit_fn, X, y, ds["n_classes"], has_proba, nll, seed=0))
                    if is_nn and mode == "addon":
                        from .nn import llc
                        t1 = time.time(); row["llc"] = llc(model, X, y); row["t_nn_llc"] = time.time() - t1
                row["fit_seconds"] = time.time() - t0
                rows.append(row)
                pd.DataFrame(rows).to_csv(part, index=False)
                print(f"[{ds['name']}/{fam.name}/s{seed}] cfg {ci} test={row['test_err']:.3f} "
                      f"train={row['train_err']:.3f} ({row['fit_seconds']:.1f}s)", flush=True)
            except Exception as e:
                print(f"[{ds['name']}/{fam.name}] cfg {ci} FAILED: {e}", flush=True)
                traceback.print_exc()
        pd.DataFrame(rows).to_csv(path, index=False)
        if os.path.exists(part):
            os.remove(part)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--collection", default=None, help="original|pmlb|noise|fixedloss (default: v1 datasets)")
    ap.add_argument("--mode", default="old", choices=["old", "full", "addon", "fidelity", "fidelity2", "probe", "v7", "v8", "v9", "poison", "v15", "v16"])
    ap.add_argument("--datasets", default=None)
    ap.add_argument("--exclude", default=None, help="comma-separated dataset names to skip")
    ap.add_argument("--families", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results")
    ap.add_argument("--replay", default=None, help="directory of earlier results whose configurations to re-run")
    ap.add_argument("--shard", default=None, help="i/k: run every k-th dataset starting at i")
    a = ap.parse_args()
    if a.collection == "poison":
        from .poison import registry as _preg
        dss = _preg()
    else:
        dss = registry_v6(a.collection) if a.collection else all_datasets()
    if a.datasets:
        keep = set(a.datasets.split(",")); dss = [d for d in dss if d["name"] in keep]
    if a.exclude:
        drop = set(a.exclude.split(",")); dss = [d for d in dss if d["name"] not in drop]
    fam_filter = set(a.families.split(",")) if a.families else None
    if a.shard:   # shard over the FULL sorted list (completed tasks are skipped inside run_dataset)
        i, k = map(int, a.shard.split("/"))
        dss = sorted(dss, key=lambda d: -len(d["ytr"]) * d["Xtr"].shape[1])[i::k]
    for d in dss:
        run_dataset(d, fam_filter, a.out, a.replay, a.mode, a.seed)


if __name__ == "__main__":
    main()
