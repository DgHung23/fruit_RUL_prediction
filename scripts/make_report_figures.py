"""Ve hinh minh hoa cho bao cao (truoc/sau tien xu ly, anh nhiet, chuoi thoi gian kham pha)."""
import argparse, sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import cv2, numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fruit_rul.config import load_config
from fruit_rul.io.session import load_session, read_thermal
from fruit_rul.pipeline import process_frame, overlay
from fruit_rul.preprocess import segmentation as seg, thermal as th

PAL = {"M1": "#257de0", "M2": "#f47230", "M3": "#00b894", "M4": "#f2a600", "M5": "#ee7fac", "M6": "#008a17"}
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 110})

ap = argparse.ArgumentParser(); ap.add_argument("--session", required=True); a = ap.parse_args()
cfg = load_config(ROOT, a.session); fruit = cfg["fruit"]
raw = ROOT / "data/raw" / fruit / a.session
proc = ROOT / "data/processed" / fruit / a.session
inter = ROOT / "data/interim" / fruit / a.session
out = ROOT / "reports/figures"; out.mkdir(parents=True, exist_ok=True)
sess = load_session(raw); fr = sess.frames()
df = pd.read_csv(proc / "features.csv"); df["time"] = pd.to_datetime(df["time"], format="ISO8601")
gain = json.loads((inter / "session_wb_gain.json").read_text())["gain_bgr"]
rgb = lambda x: cv2.cvtColor(x, cv2.COLOR_BGR2RGB)

# 1) Phan doan: anh goc -> ban do chroma -> mask -> ID
for idx in (fr["index"].iloc[0], fr["index"].iloc[-1]):
    row = fr[fr["index"] == idx].iloc[0]; bgr = cv2.imread(row["rgb_path"])
    r = process_frame(bgr, cfg, np.array(gain))
    C = seg.lab_chroma(bgr)
    fig, ax = plt.subplots(1, 4, figsize=(16, 2.9))
    ax[0].imshow(rgb(bgr)); ax[0].set_title(f"Anh goc #{idx}")
    im = ax[1].imshow(C, cmap="viridis"); ax[1].set_title(f"Lab chroma (nguong Otsu {r['seg']['threshold']:.1f})")
    ax[2].imshow(r["fg"], cmap="gray"); ax[2].set_title("Mask sau morphology")
    ax[3].imshow(rgb(overlay(r["corrected"], r["objs"]))); ax[3].set_title("Da chuan hoa mau + ID luoi")
    for x in ax: x.axis("off"); x.grid(False)
    fig.tight_layout(); fig.savefig(out / f"01_segmentation_{idx:06d}.png"); plt.close(fig)

# 2) Crop theo thoi gian: hang = qua, cot = thoi diem
times = np.linspace(0, fr["index"].nunique() - 1, 8).astype(int)
idxs = sorted(df["index"].unique()); sel = [idxs[i] for i in times]
fig, ax = plt.subplots(6, len(sel), figsize=(1.6 * len(sel), 10))
for i, fid in enumerate(["M1", "M2", "M3", "M4", "M5", "M6"]):
    for j, idx in enumerate(sel):
        rr = df[(df.fruit_id == fid) & (df["index"] == idx)]
        x = ax[i, j]; x.axis("off")
        if len(rr):
            x.imshow(rgb(cv2.imread(str(proc / rr.iloc[0]["crop_path"]))))
        if i == 0: x.set_title(pd.Timestamp(rr.iloc[0]["time"]).strftime("%d/%m %Hh") if len(rr) else "", fontsize=9)
        if j == 0: x.text(-0.15, 0.5, fid, transform=x.transAxes, ha="right", va="center", fontsize=11, color=INK)
fig.suptitle("Crop 256x256 da xoay truc chinh, xoa nen, chuan hoa mau", color=INK)
fig.tight_layout(); fig.savefig(out / "02_crops_timeline.png"); plt.close(fig)

# 3) Anh nhiet: tuong phan doi dau + ROI chieu tu RGB
treg = json.loads((inter / "thermal_registration.json").read_text())
A = np.array(treg["affine"])
th_idx = [i for i in df["index"].unique() if sess.thermal_path(sess.manifest[sess.manifest["index"] == i].iloc[0])]
# Toan phien co ~2000 anh nhiet: chi ve vai frame dai dien (vua cam qua, ban dem, luc can bang, cuoi phien)
_want = [1, 325, 757, 1225, max(th_idx)] if th_idx else []
th_idx = sorted({min(th_idx, key=lambda i: abs(i - w)) for w in _want})
fig, ax = plt.subplots(1, len(th_idx), figsize=(4 * len(th_idx), 3.3))
for x, idx in zip(np.atleast_1d(ax), sorted(th_idx)):
    row = sess.manifest[sess.manifest["index"] == idx].iloc[0]
    T = read_thermal(sess.thermal_path(row)); bgr = cv2.imread(row["rgb_path"])
    r = process_frame(bgr, cfg, np.array(gain))
    im = x.imshow(T, cmap="inferno"); plt.colorbar(im, ax=x, fraction=0.035, label="do C")
    rr = df[df["index"] == idx].iloc[0]
    Ai = A.copy(); Ai[:, 2] += [rr.get("th_offset_x", 0), rr.get("th_offset_y", 0)]
    for o in r["objs"]:
        m = th.warp_mask_to_thermal(o["mask"], Ai, T.shape, 2)
        x.contour(m, [0.5], colors="#00e5ff", linewidths=0.8)
    x.set_title(row["time"].strftime("%d/%m %H:%M") + f"  moi truong {row['env_temperature_c']:.1f} C\nROI: {rr.get('th_reg_source')}", fontsize=9)
    x.axis("off"); x.grid(False)
fig.suptitle("Anh nhiet 120x90 + ROI tung qua chieu tu mask RGB (affine)", color=INK)
fig.tight_layout(); fig.savefig(out / "03_thermal_registration.png"); plt.close(fig)

# 4) Chuoi thoi gian dac trung (KHAM PHA - khong phai nhan)
ev = df[df["handled"]].groupby("index")["time"].first()
feats = [("hue_lab_mean", "Hue Lab (do) - giam = vang dan"), ("b_mean", "b* (vang)"),
         ("yellow_frac", "Ti le dien tich vang"), ("spot_frac", "Ti le vet dom toi")]
fig, ax = plt.subplots(2, 2, figsize=(13, 7.5), sharex=True)
for x, (col, title) in zip(ax.flat, feats):
    for fid, g in df.groupby("fruit_id"):
        g = g.sort_values("time")
        x.plot(g["time"], g[col], color=PAL[fid], lw=2, marker="o", ms=3, label=fid)
        x.annotate(fid, (g["time"].iloc[-1], g[col].iloc[-1]), xytext=(4, 0), textcoords="offset points", fontsize=8, color=INK, va="center")
    for t in ev: x.axvline(t, color=INK2, lw=0.8, ls="--")
    x.set_title(title, fontsize=10, color=INK, loc="left")
ax[0, 0].legend(ncol=6, fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(0, 1.22))
fig.autofmt_xdate()
fig.suptitle("KHAM PHA (chua co nhan EOL): dac trung mau theo thoi gian; net dut = su kien cam/xoay qua", color=INK, y=1.0)
fig.tight_layout(); fig.savefig(out / "04_color_trajectories_EXPLORATORY.png", bbox_inches="tight"); plt.close(fig)

# 5) Moi truong (toan phien, 5 phut) - hai bieu do rieng, khong dung 2 truc y
e5 = pd.read_csv(inter / "env_5min.csv"); e5["time"] = pd.to_datetime(e5["time"], format="ISO8601")
m = sess.manifest
fig, ax = plt.subplots(2, 1, figsize=(13, 5.5), sharex=True)
ax[0].plot(e5["time"], e5["temperature_c"], color="#257de0", lw=1.5, label="Cam bien TH10S")
ax[0].plot(m["time"], m["thermal_mean_c"], color="#f47230", lw=1.2, label="Camera nhiet (TB toan anh)")
ax[0].set_ylabel("Nhiet do (C)"); ax[0].legend(frameon=False, ncol=2, fontsize=8)
ax[1].plot(e5["time"], e5["humidity_pct"], color="#00b894", lw=1.5); ax[1].set_ylabel("Do am (%)")
for t in ev:
    for x in ax: x.axvline(t, color=INK2, lw=0.8, ls="--")
fig.suptitle("Moi truong suot phien: chu ky ngay dem ro, am hon va nong hon ve dem", color=INK)
fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(out / "05_environment.png"); plt.close(fig)
print("Da luu hinh vao", out)
