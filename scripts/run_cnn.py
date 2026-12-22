"""CNN hoc tu dau (khong co trong so pretrained: moi truong tinh toan khong tai duoc trong so ImageNet/DINOv2)
tren anh crop 256x256 thu nho ve 64x64, leave-one-fruit-out, cung dau ra "baseline-anchored" va ham mat mat
co kiem duyet nhu deep.TorchRUL.

  python scripts/run_cnn.py --crops <thu muc chua crops/> --out experiments/2026-12-20_cnn

Cau hinh:
  cnn      : anh RGB + t
  cnn+tab  : intermediate fusion: [embedding CNN, MLP(dac trung rgb+thermal), t] -> dau ra
"""
from __future__ import annotations
import argparse, sys, time, json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
warnings.filterwarnings("ignore")
from fruit_rul.benchmark.features import prepare, subsample
from fruit_rul.benchmark.metrics import summarize
from run_benchmark import Pre, cols_for

S = 100.0
torch.set_num_threads(int(__import__("os").environ.get("TT", 4)))
RES = 64


def load_images(df, crop_root):
    arr = np.zeros((len(df), 3, RES, RES), np.uint8)
    for i, p in enumerate(df["crop_path"].to_numpy()):
        im = cv2.imread(str(Path(crop_root) / p))
        if im is None:
            continue
        im = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), (RES, RES), interpolation=cv2.INTER_AREA)
        arr[i] = im.transpose(2, 0, 1)
    return arr


class Net(nn.Module):
    def __init__(self, p_tab=0):
        super().__init__()
        ch = [3, 16, 32, 64, 64]
        layers = []
        for a, b in zip(ch[:-1], ch[1:]):
            layers += [nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.GELU(), nn.MaxPool2d(2)]
        self.cnn = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 32), nn.GELU())
        self.tab = nn.Sequential(nn.Linear(p_tab, 32), nn.GELU()) if p_tab else None
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(32 + (32 if p_tab else 0) + 1, 16), nn.GELU(), nn.Linear(16, 1))

    def forward(self, img, tab, t):
        z = [self.cnn(img)]
        if self.tab is not None:
            z.append(self.tab(tab))
        z.append((t / S).unsqueeze(-1))
        return self.head(torch.cat(z, 1)).squeeze(-1)


def to_t(x):
    return torch.tensor(x, dtype=torch.float32)


def train_predict(imgs_tr, tab_tr, tr, imgs_te, tab_te, te, use_tab, seeds=(0,), epochs=20, bs=64, rank=False, cap=None):
    """cap: nhan RUL tuyen tinh tung khuc min(RUL, cap) (giai doan dau khong phan biet duoc -> hang so)."""
    ev = tr["event"].to_numpy(bool)
    Tbar = float(tr[ev].groupby("fruit_uid")["life_h"].first().mean())
    t = to_t(tr["t_h"].to_numpy(float)); y = to_t(np.nan_to_num(tr["y"].to_numpy(float)))
    lb = to_t(tr["y_lb"].to_numpy(float)); e = torch.tensor(ev)
    if cap:
        y = y.clamp(max=cap); lb = lb.clamp(max=cap)
    anc = (lambda tt_: (Tbar - tt_).clamp(max=cap)) if cap else (lambda tt_: Tbar - tt_)
    w = to_t(1.0 / tr["fruit_uid"].map(tr["fruit_uid"].value_counts()).to_numpy(float))
    w = w / w.mean()
    Xi = torch.tensor(imgs_tr); Xt = to_t(tab_tr)
    life = to_t(tr["life_h"].to_numpy(float))
    groups = list(tr.groupby("time").indices.values())       # cac frame cung thoi diem (cac qua khac nhau)
    out = []
    T0 = time.time()
    for sd in seeds:
        torch.manual_seed(sd); np.random.seed(sd)
        net = Net(tab_tr.shape[1] if use_tab else 0)
        opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
        nsteps = (len(groups) + max(1, bs // 5) - 1) // max(1, bs // 5) if rank else (len(tr) + bs - 1) // bs
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=epochs * nsteps)
        for ep in range(epochs):
            net.train()
            perm = torch.randperm(len(tr))
            if rank:   # lo theo thoi diem: moi lo gom ~bs/5 thoi diem x moi qua train
                gp = np.random.permutation(len(groups)); per_b = max(1, bs // 5)
                batches = [torch.tensor(np.concatenate([groups[j] for j in gp[k:k + per_b]])) for k in range(0, len(gp), per_b)]
            else:
                batches = [perm[k:k + bs] for k in range(0, len(tr), bs)]
            for b in batches:
                im = Xi[b].float() / 255.0
                if np.random.rand() < 0.5:
                    im = im.flip(-1)
                if np.random.rand() < 0.5:
                    im = im.flip(-2)
                r = S * F.softplus(anc(t[b]) / S + net(im, Xt[b], t[b]))
                eb = e[b]
                loss = torch.zeros(())
                if eb.any():
                    loss = loss + (w[b][eb] * F.huber_loss(r[eb] / S, y[b][eb] / S, reduction="none", delta=0.5)).mean()
                if (~eb).any():
                    loss = loss + (w[b][~eb] * (F.relu(lb[b][~eb] - r[~eb]) / S) ** 2).mean()
                if rank:
                    # xep hang giua cac qua tai cung thoi diem: qua co su kien som hon phai co T_hat nho hon (le 10 h)
                    Th = t[b] + r
                    same = (t[b].unsqueeze(1) - t[b].unsqueeze(0)).abs() < 0.01
                    order = e[b].unsqueeze(1) & (life[b].unsqueeze(1) < life[b].unsqueeze(0))
                    m = same & order
                    if m.any():
                        loss = loss + F.relu(Th.unsqueeze(1) - Th.unsqueeze(0) + 10.0)[m].mean() / S
                opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            if ep == 0:
                print(f"    epoch 1 xong {time.time() - T0:.0f}s", flush=True)
        net.eval()
        with torch.no_grad():
            tt = to_t(te["t_h"].to_numpy(float)); ps = []
            Xe = torch.tensor(imgs_te); Te = to_t(tab_te)
            for k in range(0, len(te), 256):
                ps.append((S * F.softplus(anc(tt[k:k + 256]) / S + net(Xe[k:k + 256].float() / 255.0, Te[k:k + 256], tt[k:k + 256]))).numpy())
            o_ = np.concatenate(ps)
            out.append(np.minimum(o_, cap) if cap else o_)
    return np.mean(out, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", required=True, help="thu muc cha cua crops/ (data/processed/mango/<session>)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--configs", default="cnn,cnn+tab", help="cnn, cnn+tab, cnn+tab+env, cnn+tab+nocens, cnn+tab:s3 (3 seed)")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ds = pd.read_csv(ROOT / "data/processed/dataset.csv", low_memory=False)
    d, feats = prepare(ds)
    g = subsample(d, 30).reset_index(drop=True)
    t0 = time.time(); imgs = load_images(g, a.crops)
    missing = int((imgs.reshape(len(g), -1).max(1) == 0).sum())
    print("anh:", imgs.shape, "thieu:", missing, f"{time.time() - t0:.0f}s", flush=True)
    fruits = sorted(g["fruit_uid"].unique())
    rows, perf, allp = [], [], []
    CFG = {"cnn": ("cnn rgb-image+time", False, ["rgb", "thermal"], (0, 1)),
           "cnn+tab": ("cnn+tab intermediate image+rgb+thermal+time", True, ["rgb", "thermal"], (0, 1)),
           "cnn+tab:s3": ("cnn+tab intermediate image+rgb+thermal+time (seeds 2-4)", True, ["rgb", "thermal"], (2, 3, 4)),
           "cnn+tab+env": ("cnn+tab intermediate image+rgb+thermal+env+time", True, ["rgb", "thermal", "env"], (0, 1)),
           "cnn+tab+compact": ("cnn+tab intermediate image+compact+time", True, ["compact"], (0, 1)),
           "cnn+tab+rank": ("cnn+tab intermediate image+rgb+thermal+time +rank loss", True, ["rgb", "thermal"], (0, 1)),
           "cnn+tab+g15": ("cnn+tab intermediate image+rgb+thermal+time, 15-min training grid", True, ["rgb", "thermal"], (0, 1)),
           "cnn+tab+g15+rank": ("cnn+tab intermediate image+rgb+thermal+time, 15-min grid +rank loss", True, ["rgb", "thermal"], (0, 1)),
           "cnn+tab:rgb": ("cnn+tab intermediate image+rgb+time (no thermal)", True, ["rgb"], (0, 1)),
           "cnn+tab:rgb:s3": ("cnn+tab intermediate image+rgb+time (no thermal, seeds 2-4)", True, ["rgb"], (2, 3, 4)),
           "cnn+tab:nocens": ("cnn+tab intermediate image+rgb+thermal+time, no censored fruit in training", True, ["rgb", "thermal"], (0, 1)),
           "cnn+tab:cap96": ("cnn+tab intermediate image+rgb+thermal+time, RUL capped at 96 h", True, ["rgb", "thermal"], (0, 1)),
           "cnn+tab:cap72": ("cnn+tab intermediate image+rgb+thermal+time, RUL capped at 72 h", True, ["rgb", "thermal"], (0, 1)),
           "cnn+tab:s5": ("cnn+tab intermediate image+rgb+thermal+time (5-seed ensemble)", True, ["rgb", "thermal"], (0, 1, 2, 3, 4))}
    g15 = None
    from run_benchmark import COMPACT
    feats["compact"] = [c for c in COMPACT if c in g.columns]
    for key in a.configs.split(","):
        name, use_tab, mods, seeds = CFG[key]
        cols = cols_for(feats, mods)
        if "g15" in key and g15 is None:
            g15 = subsample(d, 15).reset_index(drop=True); imgs15 = load_images(g15, a.crops)
        GT, IT = (g15, imgs15) if "g15" in key else (g, imgs)
        ep_k = a.epochs // 2 if "g15" in key else a.epochs        # 2 lan so frame -> nua so epoch (cung so buoc)
        t1 = time.time(); preds = []
        for f in fruits:
            mtr = (GT["fruit_uid"] != f).to_numpy().copy(); mte = (g["fruit_uid"] == f).to_numpy()
            if "nocens" in key:
                mtr &= GT["event"].to_numpy(bool)
            tr, te = GT[mtr].reset_index(drop=True), g[mte].reset_index(drop=True)
            from fruit_rul.benchmark.features import cap_censored_lb
            tr = cap_censored_lb(tr)
            pre = Pre().fit(tr[cols].to_numpy(float))
            p = train_predict(IT[mtr], pre.transform(tr[cols].to_numpy(float)), tr, imgs[mte],
                              pre.transform(te[cols].to_numpy(float)), te, use_tab, seeds=seeds, epochs=ep_k,
                              rank="rank" in key, cap=float(key.split("cap")[1]) if "cap" in key else None)
            o = te[["fruit_uid", "time", "t_h", "event", "y", "y_lb", "life_h"]].copy(); o["pred"] = p
            preds.append(o)
            print(" ", name, f[-2:], f"{time.time() - t1:.0f}s", flush=True)
        P = pd.concat(preds, ignore_index=True); P["t_abs"] = P["t_h"]; P["T_abs"] = P["life_h"]
        summ, per = summarize(P)
        summ.update(name=name, model="cnn", mods="image" + ("+rgb+thermal" if use_tab else "") + "+time",
                    fusion="intermediate" if use_tab else "early", sec=round(time.time() - t1, 1))
        rows.append(summ); per["name"] = name; perf.append(per); P["name"] = name; allp.append(P)
        print(f"{name:<45} RMSE {summ['rmse_h']:6.1f}  MAE {summ['mae_h']:6.1f}  C {summ['c_index_landmark']:.3f}  LB {summ.get('lb_satisfied', np.nan):.2f}", flush=True)
        pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)       # ghi sau moi cau hinh
        pd.concat(perf).to_csv(out / "per_fruit.csv", index=False)
        pd.concat(allp).to_csv(out / "predictions.csv.gz", index=False)
    json.dump(dict(vars(a), res=RES, n=len(g), missing_images=missing), open(out / "config.json", "w"), indent=1)


if __name__ == "__main__":
    main()
