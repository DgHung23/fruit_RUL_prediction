"""Xu ly do cung do tay cho 1 phien: doc file tho -> kiem tra -> doi ID -> gan thoi gian
-> ghep voi lan chup / moi truong / dac trung anh -> xu huong -> hinh.

  python scripts/process_firmness.py --session 20261208_181219_MANGO_01

Dau ra (data/processed/<loai>/<session>/):
  firmness_long.csv            1 dong / 1 lan bam do (da doi ID, co thoi gian)
  firmness_by_measurement.csv  1 dong / (qua, lan do): trung binh, min, theo mat, theo vung,
                               + frame gan nhat, nhiet do/do am luc do, dac trung anh, su kien cam qua
  firmness_trends.csv          xu huong theo (qua, mat, vung), (qua, mat), (qua, vung), (qua)
  firmness_mapping_check.csv   kiem tra cach doi ma giay -> ID anh
Hinh: reports/figures/06_firmness_trends.png, 07_firmness_vs_color.png
"""
import argparse, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd
from fruit_rul.config import load_config
from fruit_rul.io.session import load_session
from fruit_rul.measurements import firmness as fm

ap = argparse.ArgumentParser()
ap.add_argument("--session", required=True)
ap.add_argument("--no-figures", action="store_true")
a = ap.parse_args()
cfg = load_config(ROOT, a.session); fc = cfg.get("firmness", {}); fruit = cfg["fruit"]
if not fc.get("files"):
    sys.exit(f"Phien {a.session} chua khai bao firmness.files trong configs/sessions/")
raw = ROOT / cfg["paths"]["raw"] / fruit / a.session
proc = ROOT / cfg["paths"]["processed"] / fruit / a.session; proc.mkdir(parents=True, exist_ok=True)
sess = load_session(raw)

df = fm.load_raw(fc["files"], ROOT)
df = df[df["session_id"] == a.session]
issues = fm.validate(df, fc)
if issues:
    sys.exit("Du lieu do cung loi:\n  " + "\n  ".join(issues))
df = fm.assign_fruit_ids(df, fc.get("id_map"))
df = fm.resolve_times(df, fc.get("missing_time", "session_start"), sess.manifest["time"].min(),
                     impute_times=fc.get("impute_times"))
if fc.get("exclude_uncertain"):
    df = df[~df["uncertain"]]
df["days_since_first"] = (df["time"] - df["time"].min()) / pd.Timedelta("1D")
df.to_csv(proc / "firmness_long.csv", index=False)

agg = fm.aggregate(df)
agg = fm.attach_frames(agg, sess.manifest, fc.get("max_join_gap_min", 10))
feat_p = proc / "features.csv"
feats = None
if feat_p.exists():
    feats = pd.read_csv(feat_p); feats["time"] = pd.to_datetime(feats["time"], format="ISO8601")
    agg = fm.attach_features(agg, feats)
    agg = fm.handling_context(agg, fm.handling_windows(feats))
agg.to_csv(proc / "firmness_by_measurement.csv", index=False)

tr = pd.concat([fm.trends(df, by).assign(level="+".join(by)) for by in
                [("fruit_id", "side", "region"), ("fruit_id", "side"), ("fruit_id", "region"), ("fruit_id",)]], ignore_index=True)
tr.to_csv(proc / "firmness_trends.csv", index=False)

if feats is not None and fc.get("sheet_grid"):
    chk = fm.grid_mapping_check(df, feats, fc["sheet_grid"], cfg["layout"]["ids"])
    chk.to_csv(proc / "firmness_mapping_check.csv", index=False)
    print(chk.to_string(index=False))

cols = ["fruit_id", "date", "time", "firm_mean", "firm_min", "firm_n_uncertain", "frame_index", "frame_dt_min", "env_temperature_c", "in_handling_window"]
print(agg[[c for c in cols if c in agg]].to_string(index=False))
print(tr[tr["level"] == "fruit_id"][["fruit_id", "first", "last", "pct_change", "slope_per_day"]].round(2).to_string(index=False))

if a.no_figures:
    sys.exit(0)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
PAL = {"M1": "#257de0", "M2": "#f47230", "M3": "#00b894", "M4": "#f2a600", "M5": "#ee7fac", "M6": "#008a17"}
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
REG_C = {"stem": "#257de0", "body": "#f47230", "tip": "#00b894"}
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 110})
out = ROOT / "reports/figures"; out.mkdir(parents=True, exist_ok=True)
ids = sorted(df["fruit_id"].unique()); x0 = df["time"].min().normalize()
fig, axs = plt.subplots(2, 3, figsize=(13, 6.6), sharex=True, sharey=True)
for ax, fid in zip(axs.ravel(), ids):
    g = df[df["fruit_id"] == fid]
    for (side, reg), s in g.groupby(["side", "region"]):
        s = s.sort_values("time"); x = (s["time"] - x0) / pd.Timedelta("1D")
        ls = "-" if side == "front" else "--"
        ax.plot(x, s["value"], ls, color=REG_C[reg], lw=1.4, alpha=0.85)
        u = s["uncertain"].to_numpy()
        ax.scatter(x[~u], s["value"][~u], s=22, color=REG_C[reg], zorder=3, edgecolor="white", linewidth=0.8)
        ax.scatter(x[u], s["value"][u], s=46, facecolor="white", edgecolor=REG_C[reg], linewidth=1.6, zorder=4)
    m = agg[agg["fruit_id"] == fid]
    ax.plot((m["time"] - x0) / pd.Timedelta("1D"), m["firm_mean"], color=INK, lw=2.6, zorder=5)
    sheet = g["sheet_fruit_id"].iloc[0]
    tt = tr[(tr["level"] == "fruit_id") & (tr["fruit_id"] == fid)].iloc[0]
    ax.set_title(f"{fid} (giay: {sheet})  TB {tt['first']:.0f} -> {tt['last']:.0f} ({tt['pct_change']:+.0f}%)", color=INK, fontsize=10, loc="left")
tm = agg.drop_duplicates("time").sort_values("time")
tx = (tm["time"] - x0) / pd.Timedelta("1D")
tl = [t.strftime("%d/%m") + ("*" if imp else t.strftime("\n%H:%M")) for t, imp in zip(tm["time"], tm["time_imputed"])]
for ax in axs[1]:
    ax.set_xlabel("lan do")
    ax.set_xticks(tx); ax.set_xticklabels(tl)
for ax in axs[:, 0]:
    ax.set_ylabel("do cung (Shore C)")
h = [Line2D([], [], color=REG_C[r], lw=1.6, label=l) for r, l in (("stem", "dau cuong"), ("body", "than"), ("tip", "dau nhon"))]
h += [Line2D([], [], color=INK2, ls="-", label="mat truoc (len camera)"), Line2D([], [], color=INK2, ls="--", label="mat lung"),
      Line2D([], [], color=INK, lw=2.6, label="trung binh 6 diem")]
if df["uncertain"].any():
    h.append(Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor=INK2, label="o so doc chua chac"))
fig.legend(handles=h, loc="lower center", ncol=7, frameon=False, fontsize=9)
fig.suptitle("Do cung xoai theo ngay, tung qua, mat va vung do  (*gio gia dinh: 08/12 = luc bat dau phien)", color=INK, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0.05, 1, 0.97)); fig.savefig(out / "06_firmness_trends.png", dpi=150); plt.close(fig)

if feats is not None:
    trf = tr[tr["level"] == "fruit_id"].set_index("fruit_id")
    f = feats[feats["time"] <= df["time"].max() + pd.Timedelta("3h")]
    hs = {k: np.polyfit(g["elapsed_h"] / 24, g["hue_lab_mean"], 1)[0] for k, g in f.groupby("fruit_id")}
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for fid in ids:
        ax.scatter(hs[fid], trf.loc[fid, "slope_per_day"], s=70, color=PAL.get(fid, INK2), edgecolor="white", linewidth=2, zorder=3)
        off = (-26, -12) if fid == "M2" else (7, 4)   # tranh de chu len diem M3 ngay ben canh
        ax.annotate(f"{fid}", (hs[fid], trf.loc[fid, "slope_per_day"]), xytext=off, textcoords="offset points", color=INK, fontsize=10)
    ax.axhline(0, color=INK2, lw=0.8); ax.axvline(0, color=INK2, lw=0.8)
    ax.set_xlabel("doi mau: hue Lab (do/ngay, am = vang di)")
    ax.set_ylabel("do cung TB (don vi/ngay, am = mem di)")
    chk_txt = ""
    if (proc / "firmness_mapping_check.csv").exists():
        chk = pd.read_csv(proc / "firmness_mapping_check.csv")
        chk_txt = "Spearman theo cach doi ma: " + ", ".join(f"{r.transform} {r.spearman:+.2f}" for r in chk.itertuples())
    ax.set_title("Qua mem nhanh cung la qua vang nhanh (08/12 -> 11/12)", color=INK, loc="left", fontsize=10)
    fig.text(0.01, 0.01, chk_txt, fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(out / "07_firmness_vs_color.png", dpi=150); plt.close(fig)
print("hinh ->", out)
