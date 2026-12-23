"""Benchmark RUL xoai: leave-one-fruit-out (LOFO) tren mot phien.

  python scripts/run_benchmark.py --suite core --out experiments/2026-12-20_core

Moi thi nghiem = (mo hinh, tap phuong thuc dac trung, kieu fusion). Voi moi qua lam tap test, mo hinh duoc fit
tren 5 qua con lai (impute + chuan hoa + PCA fit tren train). Du doan tren luoi 30 phut cua qua test.
Dau ra: predictions.csv (moi frame test), per_fruit.csv, summary.csv, config.json.
"""
from __future__ import annotations
import argparse, json, sys, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")
from fruit_rul.benchmark.features import prepare, subsample
from fruit_rul.benchmark.metrics import summarize
from fruit_rul.benchmark import models as M
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.cross_decomposition import PLSRegression
import lightgbm as lgb

SEED = 0


ROBUST = {"on": False}


def clamp_life(p, tr, te):
    """Tong tuoi tho du doan t + RUL khong vuot qua 1.25 x tuoi tho/can duoi lon nhat trong tap train."""
    if not ROBUST["on"]:
        return p
    lmax = 1.25 * float(tr["life_h"].max())
    return np.clip(p, 0.0, np.maximum(lmax - te["t_h"].to_numpy(), 0.0))


class Pre:
    """impute median -> chuan hoa -> (tuy chon) PCA giu toi da n thanh phan; fit tren train fold."""
    def __init__(self, pca=None):
        self.pca = pca

    def fit(self, X):
        self.imp = SimpleImputer(strategy="median").fit(X)
        Z = self.imp.transform(X)
        self.sc = StandardScaler().fit(Z)
        Z = self.sc.transform(Z)
        self.lo, self.hi = np.nanpercentile(Z, 1, axis=0), np.nanpercentile(Z, 99, axis=0)
        if self.pca:
            self.p = PCA(n_components=min(self.pca, Z.shape[1]), random_state=SEED).fit(Z)
        return self

    def transform(self, X):
        Z = self.sc.transform(self.imp.transform(X))
        Z = np.nan_to_num(Z)
        if ROBUST["on"]:
            Z = np.clip(Z, self.lo, self.hi)      # cat dac trung cua qua test ve mien gia tri cua tap train
        return self.p.transform(Z) if self.pca else Z


# ------------------------------------------------------------------ registry mo hinh
def make_model(name):
    if name == "base_meanlife":
        return M.MeanLifeBaseline()
    if name == "base_weibull":
        return M.WeibullTimeBaseline()
    kind, _, target = name.partition(":")
    target = target or "rul"
    if kind == "ridge":
        return M.TargetRegressor(Ridge(alpha=10.0), target)
    if kind == "pls":
        return M.TargetRegressor(_PLS(3), target)
    if kind == "rf":
        return M.TargetRegressor(RandomForestRegressor(300, min_samples_leaf=20, max_features=0.33, n_jobs=1, random_state=SEED), target)
    if kind == "lgbm":
        return M.TargetRegressor(_lgbm(), target)
    if kind == "resid_ridge":
        return M.ResidualOnBaseline(Ridge(alpha=50.0))
    if kind == "resid_lgbm":
        return M.ResidualOnBaseline(_lgbm(n=200))
    if kind == "coxnet":
        from sksurv.linear_model import CoxnetSurvivalAnalysis
        return M.SksurvLandmark(CoxnetSurvivalAnalysis(l1_ratio=0.5, alpha_min_ratio=0.05, n_alphas=20, fit_baseline_model=True))
    if kind == "coxph":
        from sksurv.linear_model import CoxPHSurvivalAnalysis
        return M.SksurvLandmark(CoxPHSurvivalAnalysis(alpha=10.0, ties="efron"))
    if kind == "rsf":
        from sksurv.ensemble import RandomSurvivalForest
        return M.SksurvLandmark(RandomSurvivalForest(n_estimators=150, min_samples_leaf=30, max_features="sqrt", n_jobs=1, random_state=SEED))
    if kind == "aft":
        return M.WeibullAFT(l2=0.1)
    raise ValueError(name)


class _PLS:
    def __init__(self, k): self.m = PLSRegression(n_components=k)
    def fit(self, X, y): self.m.fit(X[:, :], y); return self
    def predict(self, X): return self.m.predict(X).ravel()


def _lgbm(n=300):
    return lgb.LGBMRegressor(n_estimators=n, learning_rate=0.03, num_leaves=15, min_child_samples=30, subsample=0.8,
                             subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0, random_state=SEED, verbose=-1, n_jobs=1)


# ------------------------------------------------------------------ chay 1 thi nghiem
def cols_for(feats, mods):
    out = []
    for m in mods:
        out += feats[m]
    return out


def fit_predict(model_name, tr, te, cols, pca=None, feats=None, mods=None):
    from fruit_rul.benchmark.features import cap_censored_lb
    tr = cap_censored_lb(tr)
    if model_name.startswith("nn_"):
        return fit_predict_nn(model_name, tr, te, feats, mods)
    if cols:
        pre = Pre(pca).fit(tr[cols].to_numpy(float))
        Xtr, Xte = pre.transform(tr[cols].to_numpy(float)), pre.transform(te[cols].to_numpy(float))
    else:
        Xtr = np.zeros((len(tr), 0)); Xte = np.zeros((len(te), 0))
    m = make_model(model_name)
    if not getattr(m, "uses_censored", False):
        pass  # mo hinh tu loc qua co su kien trong fit
    m.fit(Xtr, tr)
    return np.asarray(m.predict(Xte, te), float)


def fit_predict_nn(model_name, tr, te, feats, mods):
    from fruit_rul.benchmark.deep import TorchRUL, make_windows
    arch = model_name[3:].split(":")[0]
    use_cens = not model_name.endswith(":nocens")
    cols, slices, a = [], [], 0
    for m in mods:
        c = feats[m]; cols += c
        if m != "time":
            slices.append((a, a + len(c)))
        a += len(c)
    pre = Pre().fit(tr[cols].to_numpy(float))
    Xtr, Xte = pre.transform(tr[cols].to_numpy(float)), pre.transform(te[cols].to_numpy(float))
    seq = arch in ("gru", "tcn")
    if seq:
        Xtr, Xte = make_windows(tr, Xtr, L=24), make_windows(te, Xte, L=24)   # 12 gio lich su (24 buoc 30 phut)
    m = TorchRUL(arch, slices=slices, use_cens=use_cens, epochs=150 if seq else 400, seeds=(0, 1) if seq else (0, 1, 2),
                 lr=5e-3 if seq else 3e-3)
    m.fit(Xtr, tr)
    p = m.predict(Xte, te)
    if m.gates is not None:
        GATES.append(dict(test=te["fruit_uid"].iloc[0], mods=[x for x in mods if x != "time"], gate_mean=m.gates.mean(0).tolist()))
    return p


GATES = []
# dac trung gon: mau (hue, L*, b*, vang), dom toi, kich thuoc (co ngot), entropy texture, nhiet tuong doi
COMPACT = ["hue_lab_mean__rel", "hue_lab_mean__d24", "L_mean__rel", "b_mean__rel", "yellow_frac__rel",
           "spot_frac__rel", "spot_frac__d24", "spot_density_per_10kpx__rel", "glcm_entropy__rel", "area_px__rel",
           "th_dt_bg__rel", "th_dt_bg__d24", "th_dt_env__rel"]
ARCHS = ["mlp", "gmu", "gru", "tcn"]


def run_lofo(spec, train, evalg, feats, fruits):
    """spec: dict(name, model, mods, fusion in {early, late_mean, late_stack}, pca)."""
    preds = []
    for f in fruits:
        tr = train[train["fruit_uid"] != f].reset_index(drop=True)
        te = evalg[evalg["fruit_uid"] == f].reset_index(drop=True)
        fusion = spec.get("fusion", "early")
        if fusion == "early":
            p = fit_predict(spec["model"], tr, te, cols_for(feats, spec["mods"]), spec.get("pca"), feats, spec["mods"])
        else:
            # late: mot mo hinh moi phuong thuc (luon kem thoi gian neu "time" trong mods)
            base_mods = [m for m in spec["mods"] if m != "time"]
            extra = ["time"] if "time" in spec["mods"] else []
            P = np.column_stack([fit_predict(spec["model"], tr, te, cols_for(feats, [m] + extra), spec.get("pca"), feats, [m] + extra)
                                 for m in base_mods])
            if fusion == "late_mean":
                p = P.mean(1)
            elif fusion == "late_stack":
                w = stack_weights(spec, tr, feats, base_mods, extra)
                p = P @ w
            else:
                raise ValueError(fusion)
        o = te[["fruit_uid", "time", "t_h", "event", "y", "y_lb", "life_h"]].copy()
        o["pred"] = clamp_life(p, tr, te)
        preds.append(o)
    out = pd.concat(preds, ignore_index=True)
    out["t_abs"] = out["t_h"]; out["T_abs"] = out["life_h"]
    return out


def stack_weights(spec, tr, feats, base_mods, extra):
    """Trong so khong am cho fusion muon, uoc luong bang LOFO long trong tap train (chi qua co su kien)."""
    from scipy.optimize import nnls
    rows, ys = [], []
    for g in tr.loc[tr["event"], "fruit_uid"].unique():
        itr = tr[tr["fruit_uid"] != g]; ite = tr[tr["fruit_uid"] == g]
        if itr["event"].sum() == 0:
            continue
        rows.append(np.column_stack([fit_predict(spec["model"], itr, ite, cols_for(feats, [m] + extra), spec.get("pca"), feats, [m] + extra)
                                     for m in base_mods]))
        ys.append(ite["y"].to_numpy())
    A, b = np.vstack(rows), np.concatenate(ys)
    w, _ = nnls(A, b)
    if w.sum() == 0:
        w = np.ones(len(base_mods))
    return w / w.sum()


# ------------------------------------------------------------------ cac bo thi nghiem
def suite(name):
    S = []
    add = lambda n, model, mods, fusion="early", pca=None: S.append(dict(name=n, model=model, mods=mods, fusion=fusion, pca=pca))
    if name in ("core", "all"):
        add("B0 mean-life", "base_meanlife", [])
        add("B1 Weibull(t)", "base_weibull", [])
        # don phuong thuc (kem thoi gian) va khong thoi gian
        for model in ["ridge", "rf", "lgbm"]:
            for mods in (["rgb"], ["thermal"], ["env"], ["firm"], ["rgb", "time"], ["thermal", "time"], ["env", "time"], ["firm", "time"]):
                add(f"{model} {'+'.join(mods)}", model, mods)
            # early fusion camera (rgb+thermal) +/- env, +/- firm
            for mods in (["rgb", "thermal", "time"], ["rgb", "thermal", "env", "time"], ["rgb", "thermal", "env", "firm", "time"]):
                add(f"{model} early {'+'.join(mods)}", model, mods)
            for fu in ("late_mean", "late_stack"):
                add(f"{model} {fu} rgb|thermal|env +time", model, ["rgb", "thermal", "env", "time"], fu)
    if name in ("targets", "all"):
        for model in ["ridge", "lgbm"]:
            for tgt in ["life", "frac"]:
                for mods in (["rgb", "thermal", "time"], ["rgb", "thermal", "env", "time"]):
                    add(f"{model}:{tgt} early {'+'.join(mods)}", f"{model}:{tgt}", mods)
        add("resid_ridge rgb+thermal", "resid_ridge", ["rgb", "thermal"])
        add("resid_lgbm rgb+thermal", "resid_lgbm", ["rgb", "thermal"])
        add("resid_ridge rgb+thermal+env", "resid_ridge", ["rgb", "thermal", "env"])
    if name in ("survival", "all"):
        for model in ["aft", "coxnet", "rsf"]:
            for mods in (["time"], ["rgb", "thermal", "time"], ["rgb", "thermal", "env", "time"], ["rgb", "thermal", "env", "firm", "time"]):
                add(f"{model} {'+'.join(mods)}", model, mods, pca=(12 if model in ("aft",) else None))
    if name in ("round2", "all"):
        # vong 2: bo dac trung gon theo sinh ly chin/hong (giam qua khop khi chi co 3-4 qua co su kien de hoc)
        for model in ["ridge:life", "lgbm:life", "rsf", "nn_mlp", "nn_tcn"]:
            add(f"{model} compact+time", model, ["compact", "time"])
        add("nn_mlp compact+env+time", "nn_mlp", ["compact", "env", "time"])
        add("nn_gmu compact|env +time", "nn_gmu", ["compact", "env", "time"])
        # ablation phuong thuc cho mo hinh chinh
        add("nn_mlp rgb+time", "nn_mlp", ["rgb", "time"])
        add("nn_mlp thermal+time", "nn_mlp", ["thermal", "time"])
        add("nn_mlp rgb+thermal (no time)", "nn_mlp", ["rgb", "thermal"])
        add("nn_mlp rgb+thermal+firm+time", "nn_mlp", ["rgb", "thermal", "firm", "time"])
        add("nn_mlp firm+time", "nn_mlp", ["firm", "time"])
        add("nn_mlp:nocens rgb+thermal+time", "nn_mlp:nocens", ["rgb", "thermal", "time"])
    if name == "robust":
        for model, mods in [("ridge:life", ["rgb", "thermal", "time"]), ("ridge:life", ["rgb", "thermal", "env", "time"]),
                            ("ridge", ["rgb", "thermal", "env", "time"]), ("lgbm", ["rgb", "thermal", "time"]),
                            ("rf", ["rgb"]), ("rsf", ["rgb", "thermal", "env", "time"]),
                            ("nn_mlp", ["rgb", "thermal", "time"]), ("nn_mlp", ["rgb", "thermal", "env", "time"]),
                            ("nn_mlp", ["thermal", "time"]), ("nn_mlp", ["firm", "time"]), ("nn_mlp", ["compact", "time"]),
                            ("nn_mlp", ["rgb", "thermal", "firm", "time"]), ("nn_gmu", ["rgb", "thermal", "env", "time"]),
                            ("ridge:life", ["compact", "time"]), ("nn_tcn", ["rgb", "thermal", "time"])]:
            add(f"{model} {'+'.join(mods)}", model, mods)
        add("B0 mean-life", "base_meanlife", [])
    if name in ("deep", "all"):
        for arch in [a for a in ["mlp", "gmu", "gru", "tcn"] if a in ARCHS]:
            for mods in (["rgb", "thermal", "time"], ["rgb", "thermal", "env", "time"]):
                add(f"nn_{arch} {'+'.join(mods)}", f"nn_{arch}", mods)
        add("nn_mlp:nocens rgb+thermal+env+time", "nn_mlp:nocens", ["rgb", "thermal", "env", "time"])
        add("nn_gmu:nocens rgb+thermal+env+time", "nn_gmu:nocens", ["rgb", "thermal", "env", "time"])
        add("nn_mlp time", "nn_mlp", ["time"])
        add("nn_mlp late_mean rgb|thermal|env +time", "nn_mlp", ["rgb", "thermal", "env", "time"], "late_mean")
        add("nn_gmu rgb+thermal+env+firm+time", "nn_gmu", ["rgb", "thermal", "env", "firm", "time"])
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="core")
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-min", type=int, default=30)
    ap.add_argument("--eval-min", type=int, default=30)
    ap.add_argument("--drop-fruit", default="", help="vd M2 (ablation)")
    ap.add_argument("--only", default="", help="chi chay thi nghiem co ten chua chuoi nay")
    ap.add_argument("--robust", action="store_true", help="cat dac trung test ve mien train (p1-p99) + chan tuoi tho du doan")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ROBUST["on"] = a.robust
    ds = pd.read_csv(ROOT / "data/processed/dataset.csv", low_memory=False)
    d, feats = prepare(ds)
    feats["compact"] = [c for c in COMPACT if c in d.columns]
    if a.drop_fruit:
        d = d[~d["fruit_uid"].str.endswith("/" + a.drop_fruit)].reset_index(drop=True)
    train = subsample(d, a.train_min); evalg = subsample(d, a.eval_min)
    fruits = sorted(d["fruit_uid"].unique())
    allp, rows, perf = [], [], []
    specs = [s for s in suite(a.suite) if a.only in s["name"]]
    for s in specs:
        t0 = time.time()
        p = run_lofo(s, train, evalg, feats, fruits)
        summ, per = summarize(p)
        if a.robust:
            s = dict(s, name=s["name"] + " [robust]")
        summ.update(name=s["name"], model=s["model"], mods="+".join(s["mods"]), fusion=s["fusion"], sec=round(time.time() - t0, 1))
        rows.append(summ)
        per["name"] = s["name"]; perf.append(per)
        p["name"] = s["name"]; allp.append(p)
        print(f"{s['name']:<45} RMSE {summ['rmse_h']:6.1f}  MAE {summ['mae_h']:6.1f}  C {summ['c_index_landmark']:.3f}  "
              f"LB {summ.get('lb_satisfied', np.nan):.2f}  ({summ['sec']}s)", flush=True)
    cols = ["name", "model", "mods", "fusion", "rmse_h", "rmse_h_sd", "mae_h", "bias_h", "mae_late48_h", "phm_day",
            "alpha_acc", "lb_satisfied", "lb_violation_h", "c_index_landmark", "sec"]
    pd.DataFrame(rows).reindex(columns=cols).to_csv(out / "summary.csv", index=False)   # khong co qua kiem duyet -> cot LB trong
    pd.concat(perf).to_csv(out / "per_fruit.csv", index=False)
    pd.concat(allp).to_csv(out / "predictions.csv.gz", index=False)
    if GATES:
        json.dump(GATES, open(out / "gmu_gates.json", "w"), indent=1)
    json.dump(dict(vars(a), n_frames=len(d), n_train=len(train), n_eval=len(evalg), feats={k: v for k, v in feats.items()},
                   labels=pd.read_csv(ROOT / "data/labels/eol.csv").to_dict("records")), open(out / "config.json", "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
