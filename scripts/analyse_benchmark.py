"""Gom ket qua benchmark, phan tich theo qua / theo tam du bao, khoang du doan conformal, lam muot nhan qua,
va ve hinh cho bai bao.

  python scripts/analyse_benchmark.py --exp experiments --out experiments/analysis
"""
from __future__ import annotations
import argparse, sys, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fruit_rul.benchmark.metrics import summarize

LABEL = {"B0 mean-life": "B0 mean lifetime", "B1 Weibull(t)": "B1 Weibull(t)",
         "cnn+tab intermediate image+rgb+thermal+time": "CNN + RGB/thermal features (intermediate)",
         "nn_mlp rgb+thermal+time": "MLP, RGB+thermal (early)", "ridge:life early rgb+thermal+env+time": "Ridge, lifetime target",
         "nn_tcn rgb+thermal+time": "TCN, RGB+thermal", "rsf rgb+thermal+env+time": "Random survival forest",
         "cnn rgb-image+time": "CNN, image only", "aft rgb+thermal+env+firm+time": "Weibull AFT, RGB+thermal+env+firmness",
         "nn_mlp rgb+thermal+env+time": "MLP, RGB+thermal+env (early)", "aft rgb+thermal+env+time": "Weibull AFT, RGB+thermal+env", "lgbm early rgb+thermal+time": "LightGBM, RGB+thermal"}
# bang mau phan loai mac dinh (dataviz skill, references/palette.md, light), dung theo thu tu co dinh
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})


def load(exp_dir):
    S, P, F = [], [], []
    for d in sorted(Path(exp_dir).glob("2026-*")):
        if not (d / "summary.csv").exists():
            continue
        s = pd.read_csv(d / "summary.csv"); s["exp"] = d.name; S.append(s)
        p = pd.read_csv(d / "predictions.csv.gz"); p["exp"] = d.name; P.append(p)
        f = pd.read_csv(d / "per_fruit.csv"); f["exp"] = d.name; F.append(f)
    S = pd.concat(S, ignore_index=True); P = pd.concat(P, ignore_index=True); F = pd.concat(F, ignore_index=True)
    # cung ten o nhieu thu muc (chay lai): giu ban moi nhat
    S = S.drop_duplicates("name", keep="last")
    keep = set(zip(S["exp"], S["name"]))
    P = P[[k in keep for k in zip(P["exp"], P["name"])]]
    F = F[[k in keep for k in zip(F["exp"], F["name"])]]
    P["fruit"] = P["fruit_uid"].str[-2:]; F["fruit"] = F["fruit_uid"].str[-2:]
    return S, P, F


def causal_smooth(g, alpha):
    """s_t = alpha (s_{t-1} - dt) + (1 - alpha) p_t : RUL du doan giam dung 1 h/h giua hai frame, tron voi du doan moi."""
    g = g.sort_values("t_h"); p = g["pred"].to_numpy(); t = g["t_h"].to_numpy(); s = np.empty_like(p)
    for i in range(len(p)):
        s[i] = p[i] if i == 0 else max(alpha * (s[i - 1] - (t[i] - t[i - 1])) + (1 - alpha) * p[i], 0.0)
    g = g.copy(); g["pred"] = s
    return g


def conformal(P_model, q=0.8):
    """Do rong khoang = phan vi q cua |loi| cac qua co su kien KHAC; tra do phu tren qua test va do rong TB."""
    ev = P_model[P_model["event"]]
    rows = []
    for f, g in P_model.groupby("fruit"):
        others = ev[ev["fruit"] != f]
        w = np.quantile(np.abs(others["pred"] - others["y"]), q)
        if g["event"].iloc[0]:
            cov = float(np.mean(np.abs(g["pred"] - g["y"]) <= w))
        else:
            cov = float(np.mean(g["pred"] + w >= g["y_lb"]))   # khoang con chua can duoi
        rows.append(dict(fruit=f, event=bool(g["event"].iloc[0]), width_h=w, coverage=cov))
    return pd.DataFrame(rows)


def prognostic_horizon(P_model, tol_h=24.0):
    """PH (Saxena et al. 2010, dang tuyet doi): voi moi qua co su kien, khoang thoi gian truoc EOL ma tu do du doan
    luon nam trong +-tol_h gio quanh RUL that. Tra trung binh macro (gio)."""
    out = []
    for f, g in P_model[P_model["event"]].groupby("fruit"):
        g = g.sort_values("t_h"); bad = np.abs(g["pred"] - g["y"]).to_numpy() > tol_h
        if bad.all():
            out.append(0.0); continue
        last_bad = np.nonzero(bad)[0].max() if bad.any() else -1
        out.append(float(g["y"].iloc[last_bad + 1]) if last_bad + 1 < len(g) else 0.0)
    return float(np.mean(out))


def horizon_table(P_model):
    ev = P_model[P_model["event"]].copy()
    ev["h"] = pd.cut(ev["y"], [-1, 24, 48, 96, 1e9], labels=["0-24", "24-48", "48-96", ">96"])
    return ev.groupby(["h", "fruit"], observed=True).apply(lambda g: np.mean(np.abs(g["pred"] - g["y"]))).unstack().mean(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default=str(ROOT / "experiments"))
    ap.add_argument("--out", default=str(ROOT / "experiments/analysis"))
    ap.add_argument("--key", nargs="*", default=[])
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    S, P, F = load(a.exp)
    # thang/thua so voi B0 theo qua (qua co su kien)
    b0 = F[(F["name"] == "B0 mean-life") & F["event"]].set_index("fruit")["rmse_h"]
    wins = F[F["event"]].groupby("name").apply(lambda g: int(sum(g.set_index("fruit")["rmse_h"] < b0.reindex(g["fruit"]).values)))
    S["wins_vs_B0"] = S["name"].map(wins)
    per = F[F["event"]].pivot_table(index="name", columns="fruit", values="rmse_h")
    S = S.join(per.add_prefix("rmse_"), on="name")
    S["ph24_h"] = S["name"].map({n: prognostic_horizon(g) for n, g in P.groupby("name")})
    S = S.sort_values("rmse_h")
    S.to_csv(out / "leaderboard.csv", index=False)
    # lam muot nhan qua cho moi mo hinh (alpha co dinh 0.8 truoc khi xem ket qua)
    rows = []
    for name, g in P.groupby("name"):
        gs = pd.concat([causal_smooth(x, 0.8) for _, x in g.groupby("fruit_uid")])
        s, _ = summarize(gs)
        rows.append(dict(name=name, rmse_raw=S.set_index("name").loc[name, "rmse_h"], rmse_smooth=s["rmse_h"],
                         mae_smooth=s["mae_h"], c_smooth=s["c_index_landmark"], lb_smooth=s.get("lb_satisfied")))
    pd.DataFrame(rows).sort_values("rmse_smooth").to_csv(out / "smoothing.csv", index=False)
    # bang tom tat cho cac mo hinh chinh
    keys = a.key or S["name"].head(8).tolist()
    keys = ["B0 mean-life", "B1 Weibull(t)"] + [k for k in keys if k not in ("B0 mean-life", "B1 Weibull(t)")]
    hz, cf = {}, []
    for k in keys:
        pm = P[P["name"] == k]
        hz[k] = horizon_table(pm)
        c = conformal(pm); c["name"] = k; cf.append(c)
    pd.DataFrame(hz).T.to_csv(out / "horizon_mae.csv")
    cf = pd.concat(cf); cf.to_csv(out / "conformal80.csv", index=False)
    json.dump(dict(keys=keys), open(out / "keys.json", "w"))
    figures(S, P, keys, out)
    print(S[["name", "rmse_h", "mae_h", "c_index_landmark", "lb_satisfied", "wins_vs_B0", "ph24_h"]].head(25).to_string(index=False))


def figures(S, P, keys, out):
    lab = pd.read_csv(ROOT / "data/labels/eol.csv")
    # 1) quy dao RUL tung qua: that, B0, mo hinh tot nhat
    best = keys[2]
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.2), sharex=True, sharey=True)
    for ax, f in zip(axs.ravel(), ["M1", "M2", "M3", "M4", "M5", "M6"]):
        for i, (k, lbl) in enumerate([("B0 mean-life", "B0 mean lifetime"), (best, best)]):
            g = P[(P["name"] == k) & (P["fruit"] == f)].sort_values("t_h")
            ax.plot(g["t_h"], g["pred"], color=C[i], lw=1.4, label=LABEL.get(lbl, lbl))
        g = P[(P["name"] == best) & (P["fruit"] == f)].sort_values("t_h")
        if g["event"].iloc[0]:
            ax.plot(g["t_h"], g["y"], color=INK, lw=1.2, ls="--", label="true RUL")
        else:
            ax.plot(g["t_h"], g["y_lb"], color=INK2, lw=1.2, ls=":", label="lower bound (censored)")
        ax.set_title(f + (" (censored)" if not g["event"].iloc[0] else ""), fontsize=9, color=INK)
        ax.set_ylim(0, 360)
    for ax in axs[1]:
        ax.set_xlabel("elapsed time (h)")
    for ax in axs[:, 0]:
        ax.set_ylabel("RUL (h)")
    h, l = [], []
    for ax in axs.ravel():
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh); l.append(ll)
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=8)
    fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(out / "fig_trajectories.png", dpi=200); plt.close(fig)
    # 2) MAE theo tam du bao
    hz = pd.read_csv(out / "horizon_mae.csv", index_col=0)
    sel = [k for k in keys[:5]]
    fig, ax = plt.subplots(figsize=(5.6, 3.3))
    x = np.arange(hz.shape[1]); wdt = 0.8 / len(sel)
    for i, k in enumerate(sel):
        ax.bar(x + i * wdt - 0.4 + wdt / 2, hz.loc[k].values, wdt - 0.03, color=C[i], label=LABEL.get(k, k))
    ax.set_xticks(x); ax.set_xticklabels([c + " h" for c in hz.columns]); ax.set_xlabel("true RUL")
    ax.set_ylabel("MAE (h)"); ax.grid(axis="x", visible=False)
    fig.legend(loc="upper center", ncol=2, fontsize=7)
    fig.tight_layout(rect=(0, 0, 1, 0.8)); fig.savefig(out / "fig_horizon.png", dpi=200); plt.close(fig)
    # 3) Kaplan-Meier 6 qua
    T = []
    for _, r in lab.iterrows():
        t0 = pd.Timestamp("2026-12-08T18:15:00+07:00")
        if isinstance(r["eol_time"], str):
            T.append(((pd.Timestamp(r["eol_time"]) - t0) / pd.Timedelta("1h"), 1, r["fruit_id"]))
        else:
            T.append(((pd.Timestamp(r["censor_time"]) - t0) / pd.Timedelta("1h"), 0, r["fruit_id"]))
    T.sort()
    s, xs, ys = 1.0, [0], [1.0]; n = len(T)
    for i, (t, e, fid) in enumerate(T):
        xs.append(t); ys.append(s)
        if e:
            s *= (1 - 1 / (n - i))
        xs.append(t); ys.append(s)
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    ax.plot(xs + [max(280, xs[-1] + 10)], ys + [s], color=C[0], lw=2)
    for t, e, fid in T:
        ax.annotate(fid, (t, 1.02 if e else s), fontsize=7, color=INK2, ha="center")
    ax.set_xlabel("time since start (h)"); ax.set_ylabel("fraction not yet at EOL"); ax.set_ylim(0, 1.1)
    fig.tight_layout(); fig.savefig(out / "fig_km.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    main()
