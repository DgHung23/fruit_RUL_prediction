"""Giai thich mo hinh tot nhat (CNN + dac trung RGB/nhiet, intermediate fusion) theo tung fold LOFO.

  python scripts/run_xai.py --crops <crops root> --out experiments/2026-12-21_xai [--seeds 0]

Xuat:
  gradcam_<fruit>.png      Grad-CAM (dau ra tho o truoc softplus) tren anh crop tai nhieu moc RUL
  group_importance.csv     tam quan trong theo nhom dau vao, 3 kieu:
                             perm_time  : xao tron nhom do theo thoi gian trong qua test
                             swap_fruit : thay nhom do bang gia tri cua qua KHAC cung thoi diem (qua train)
                             zero       : dat nhom ve gia tri trung binh train (0 sau chuan hoa / anh xam)
  feature_importance.csv   permutation tung dac trung bang (nhanh tab)
  decomp.csv               tach du doan: phan giai thich boi thoi gian (B0) va phan rieng cua qua
  shap_lgbm.csv            TreeSHAP cua LightGBM rgb+thermal+env+time (so sanh)
  predictions.csv.gz       du doan + cac bien the
"""
from __future__ import annotations
import argparse, json, sys, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
warnings.filterwarnings("ignore")
from fruit_rul.benchmark.features import prepare, subsample
from run_benchmark import Pre, cols_for
from run_cnn import Net, load_images, to_t, S

torch.set_num_threads(int(__import__("os").environ.get("TT", 4)))


def train_net(imgs, tab, tr, seed, epochs=20, bs=64):
    ev = tr["event"].to_numpy(bool)
    Tbar = float(tr[ev].groupby("fruit_uid")["life_h"].first().mean())
    t = to_t(tr["t_h"].to_numpy(float)); y = to_t(np.nan_to_num(tr["y"].to_numpy(float)))
    lb = to_t(tr["y_lb"].to_numpy(float)); e = torch.tensor(ev)
    w = to_t(1.0 / tr["fruit_uid"].map(tr["fruit_uid"].value_counts()).to_numpy(float)); w = w / w.mean()
    Xi = torch.tensor(imgs); Xt = to_t(tab)
    torch.manual_seed(seed); np.random.seed(seed)
    net = Net(tab.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=epochs * ((len(tr) + bs - 1) // bs))
    for ep in range(epochs):
        net.train(); perm = torch.randperm(len(tr))
        for k in range(0, len(tr), bs):
            b = perm[k:k + bs]
            im = Xi[b].float() / 255.0
            if np.random.rand() < 0.5: im = im.flip(-1)
            if np.random.rand() < 0.5: im = im.flip(-2)
            r = S * F.softplus((Tbar - t[b]) / S + net(im, Xt[b], t[b]))
            eb = e[b]; loss = torch.zeros(())
            if eb.any():
                loss = loss + (w[b][eb] * F.huber_loss(r[eb] / S, y[b][eb] / S, reduction="none", delta=0.5)).mean()
            if (~eb).any():
                loss = loss + (w[b][~eb] * (F.relu(lb[b][~eb] - r[~eb]) / S) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    net.eval()
    return net, Tbar


@torch.no_grad()
def predict(net, Tbar, imgs, tab, tt):
    out = []
    for k in range(0, len(tt), 256):
        ti = to_t(tt[k:k + 256])
        out.append((S * F.softplus((Tbar - ti) / S + net(torch.tensor(imgs[k:k + 256]).float() / 255.0,
                                                          to_t(tab[k:k + 256]), ti))).numpy())
    return np.concatenate(out)


def gradcam(net, img_u8, tab_row, t_h):
    """Grad-CAM tren khoi conv cuoi (truoc MaxPool cuoi), muc tieu = dau ra tho o (RUL tang theo o).
    Tra ve ban do dau "lam RUL GIAM" (gradient am) vi day la vung bao hieu hong."""
    acts = {}
    conv = net.cnn[14]                               # GELU cua khoi thu 4 (ban do 8x8)
    h = conv.register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
    x = torch.tensor(img_u8[None]).float() / 255.0
    net.zero_grad()
    o = net(x, to_t(tab_row[None]), to_t(np.array([t_h])))
    a = acts["a"]; a.retain_grad()
    (-o.sum()).backward()                            # huong lam giam RUL
    h.remove()
    wts = a.grad.mean((2, 3), keepdim=True)
    cam = F.relu((wts * a).sum(1))[0].detach().numpy()
    return cam / (cam.max() + 1e-8), float(o)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default="0"); ap.add_argument("--epochs", type=int, default=20)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ds = pd.read_csv(ROOT / "data/processed/dataset.csv", low_memory=False)
    d, feats = prepare(ds)
    g = subsample(d, 30).reset_index(drop=True)
    imgs = load_images(g, a.crops)
    cols = cols_for(feats, ["rgb", "thermal"]); groups = {"rgb": feats["rgb"], "thermal": feats["thermal"]}
    fruits = sorted(g["fruit_uid"].unique()); seeds = [int(s) for s in a.seeds.split(",")]
    rng = np.random.default_rng(0)
    gi_rows, fi_rows, dec_rows, P = [], [], [], []
    import cv2, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    for f in fruits:
        t1 = time.time()
        mtr = (g["fruit_uid"] != f).to_numpy(); mte = ~mtr
        tr, te = g[mtr].reset_index(drop=True), g[mte].reset_index(drop=True)
        pre = Pre().fit(tr[cols].to_numpy(float))
        Xtr, Xte = pre.transform(tr[cols].to_numpy(float)), pre.transform(te[cols].to_numpy(float))
        nets = [train_net(imgs[mtr], Xtr, tr, s, a.epochs) for s in seeds]
        tt = te["t_h"].to_numpy(float); Ite = imgs[mte]
        pr = lambda I, X, T=tt: np.mean([predict(n, Tb, I, X, T) for n, Tb in nets], 0)
        base = pr(Ite, Xte)
        o = te[["fruit_uid", "time", "t_h", "event", "y", "y_lb", "life_h"]].copy(); o["pred"] = base
        Tbar = nets[0][1]; o["b0"] = np.maximum(Tbar - tt, 0)
        # bien the dau vao
        # 1) swap_fruit: gia tri cua cac qua train cung thoi diem (lay ngau nhien 1 qua moi frame)
        key = tr.groupby("time").indices
        idx_sw = np.array([rng.choice(key[t]) if t in key else -1 for t in te["time"]])
        ok = idx_sw >= 0
        Itr, Xtr_ = imgs[mtr], Xtr
        def swapped(part):
            I, X = Ite.copy(), Xte.copy()
            if part == "image": I[ok] = Itr[idx_sw[ok]]
            else:
                cj = [cols.index(c) for c in groups[part]]
                X[np.ix_(ok, cj)] = Xtr_[idx_sw[ok]][:, cj]
            return I, X
        def permuted(part):
            I, X = Ite.copy(), Xte.copy(); p = rng.permutation(len(te))
            if part == "image": I = I[p]
            else:
                cj = [cols.index(c) for c in groups[part]]; X[:, cj] = X[p][:, cj]
            return I, X
        def zeroed(part):
            I, X = Ite.copy(), Xte.copy()
            if part == "image": I = np.full_like(I, int(Itr.mean()))
            else:
                cj = [cols.index(c) for c in groups[part]]; X[:, cj] = 0.0
            return I, X
        for part in ["image", "rgb", "thermal"]:
            for kind, fn in (("swap_fruit", swapped), ("perm_time", permuted), ("zero", zeroed)):
                I, X = fn(part); pv = pr(I, X)
                o[f"pred_{kind}_{part}"] = pv
        # thoi gian: dich t +-24h (mo hinh co dua vao dong ho khong?)
        for dt in (-24, 24):
            o[f"pred_t{dt:+d}"] = pr(Ite, Xte, np.clip(tt + dt, 0, None)) + 0  # cung anh, dong ho lech
        # tung dac trung bang (perm_time)
        for j, c in enumerate(cols):
            X = Xte.copy(); X[:, j] = X[rng.permutation(len(te)), j]
            pv = pr(Ite, X)
            ev = o["event"].to_numpy(bool)
            if ev.any():
                d_rmse = np.sqrt(np.mean((pv[ev] - o["y"][ev]) ** 2)) - np.sqrt(np.mean((base[ev] - o["y"][ev]) ** 2))
            else:
                d_rmse = np.nan
            fi_rows.append(dict(fruit=f[-2:], feature=c, group="rgb" if c in groups["rgb"] else "thermal",
                                d_rmse=d_rmse, mean_abs_change=np.mean(np.abs(pv - base))))
        P.append(o)
        # Grad-CAM tai cac moc thoi gian
        moments = [24, 72, 120, 168, 216, 250]
        fig, ax = plt.subplots(2, len(moments), figsize=(2.2 * len(moments), 4.6))
        for k, tm in enumerate(moments):
            j = int(np.argmin(np.abs(tt - tm)))
            cam, ov = gradcam(nets[0][0], Ite[j], Xte[j], tt[j])
            full = cv2.imread(str(Path(a.crops) / te["crop_path"].iloc[j]))[:, :, ::-1]
            cam_u = cv2.resize(cam, (full.shape[1], full.shape[0]))
            ax[0, k].imshow(full); ax[0, k].axis("off")
            yt = o["y"].iloc[j]; lab = f"RUL that {yt:.0f}h" if np.isfinite(yt) else f">{o['y_lb'].iloc[j]:.0f}h"
            ax[0, k].set_title(f"t={tt[j]:.0f}h\n{lab}\ndu doan {base[j]:.0f}h", fontsize=7)
            ax[1, k].imshow(full); ax[1, k].imshow(cam_u, cmap="jet", alpha=0.45); ax[1, k].axis("off")
        fig.suptitle(f"{f[-2:]}: Grad-CAM (vung lam du doan RUL giam)", fontsize=9); fig.tight_layout()
        fig.savefig(out / f"gradcam_{f[-2:]}.png", dpi=110); plt.close(fig)
        print(f, f"{time.time() - t1:.0f}s", flush=True)
    P = pd.concat(P, ignore_index=True); P.to_csv(out / "predictions.csv.gz", index=False)
    # tong hop nhom
    E = P[P["event"]]
    rm = lambda c: E.groupby("fruit_uid").apply(lambda x: np.sqrt(np.mean((x[c] - x["y"]) ** 2))).mean()
    rb = rm("pred")
    for c in [c for c in P.columns if c.startswith("pred_")]:
        gi_rows.append(dict(variant=c[5:], macro_rmse=rm(c), d_rmse=rm(c) - rb,
                            mean_abs_change_all=np.mean(np.abs(P[c] - P["pred"]))))
    gi = pd.DataFrame(gi_rows); gi.loc[len(gi)] = dict(variant="(goc)", macro_rmse=rb, d_rmse=0, mean_abs_change_all=0)
    gi.loc[len(gi)] = dict(variant="B0 (chi thoi gian)", macro_rmse=rm("b0"), d_rmse=rm("b0") - rb, mean_abs_change_all=np.nan)
    gi.to_csv(out / "group_importance.csv", index=False); print(gi.round(2).to_string())
    fi = pd.DataFrame(fi_rows).groupby(["feature", "group"]).agg(d_rmse=("d_rmse", "mean"), change=("mean_abs_change", "mean")).reset_index()
    fi.sort_values("change", ascending=False).to_csv(out / "feature_importance.csv", index=False)
    print(fi.sort_values("change", ascending=False).head(15).round(2).to_string())
    # tach du doan: tai cung t, cac qua khac nhau bao nhieu (phan rieng cua qua) so voi thay doi theo thoi gian
    P["resid_vs_b0"] = P["pred"] - P["b0"]
    dec = P.groupby("fruit_uid").agg(mean_pred_minus_b0=("resid_vs_b0", "mean"), sd_pred_minus_b0=("resid_vs_b0", "std"),
                                     life=("life_h", "first")).reset_index()
    dec.to_csv(out / "decomp.csv", index=False); print(dec.round(1).to_string())
    json.dump(dict(vars(a), cols=cols), open(out / "config.json", "w"), indent=1)


if __name__ == "__main__":
    main()
