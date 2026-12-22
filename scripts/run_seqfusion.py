"""Vong 3: CNN + RNN hoc dau-cuoi tren CA CHUOI cua moi qua, va sweep to hop du lieu x kieu fusion x mo hinh thoi gian.

Moi qua la mot chuoi tren luoi 30 phut. Tai moi buoc t:
  anh crop 48x48 -> CNN -> e_img (32)            (neu co 'img')
  moi khoi dac trung m (rgb/thermal/env/firm) -> Linear+GELU -> e_m (32)
  fusion theo buoc: early (noi dac trung tho roi ma hoa chung) | concat | gmu (cong co dieu kien) | attn (self-attention
  giua cac token phuong thuc)
  + t/S -> mo hinh thoi gian NHAN QUA tren toan bo lich su: none | gru | lstm | tcn | tf (Transformer co mat na nhan qua)
  -> RUL = S softplus((Tbar - t)/S + o_t)   (neo vao baseline B0, giong deep.py)
Mat mat: Huber tren qua co su kien + hinge binh phuong voi can duoi cho qua bi kiem duyet; moi qua trong so bang nhau.
Tuy chon --aux: them dau du doan do cung hien tai (noi suy tu cac lan do, CHI lam nhan huan luyen, khong lam dau vao).
Danh gia LOFO 6 qua, cung metrics voi run_benchmark.py.

  python scripts/run_seqfusion.py --crops <processed session dir> --out experiments/2026-12-20_seqfusion --suite main
"""
from __future__ import annotations
import argparse, json, sys, time, warnings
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
from run_benchmark import Pre

S = 100.0
RES = 48
D = 32
import os
torch.set_num_threads(int(os.environ.get("TT", "1")))


def load_images(df, crop_root):
    arr = np.zeros((len(df), 3, RES, RES), np.uint8)
    for i, p in enumerate(df["crop_path"].to_numpy()):
        im = cv2.imread(str(Path(crop_root) / p))
        if im is not None:
            arr[i] = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), (RES, RES), interpolation=cv2.INTER_AREA).transpose(2, 0, 1)
    return arr


def firm_target(g):
    """Do cung trung binh noi suy tuyen tinh theo thoi gian (chi dung lam nhan phu khi train)."""
    fm = pd.read_csv(ROOT / "data/processed/mango/20261208_181219_MANGO_01/firmness_by_measurement.csv")
    fm["t"] = pd.to_datetime(fm["time"], format="ISO8601", utc=True)
    out = np.full(len(g), np.nan)
    for fid, h in fm.groupby("fruit_id"):
        m = (g["fruit_uid"].str.endswith("/" + fid)).to_numpy()
        tt = (g.loc[m, "time"] - pd.Timestamp("2026-01-01", tz="UTC")) / pd.Timedelta("1h")
        th = (h["t"] - pd.Timestamp("2026-01-01", tz="UTC")) / pd.Timedelta("1h")
        o = np.argsort(th.to_numpy())
        out[m] = np.interp(tt.to_numpy(), th.to_numpy()[o], h["firm_mean"].to_numpy()[o])
    return out / 100.0


# ---------------------------------------------------------------- mang
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        ch = [3, 16, 32, 64]
        L = []
        for a, b in zip(ch[:-1], ch[1:]):
            L += [nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.GELU(), nn.MaxPool2d(2)]
        self.f = nn.Sequential(*L, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, D), nn.GELU())

    def forward(self, x):
        return self.f(x)


class CausalTCN(nn.Module):
    def __init__(self, d, dil=(1, 2, 4, 8, 16)):
        super().__init__()
        self.c = nn.ModuleList([nn.Conv1d(d, d, 3, dilation=k) for k in dil]); self.p = [2 * k for k in dil]

    def forward(self, x):            # x: 1, T, d
        z = x.transpose(1, 2)
        for c, p in zip(self.c, self.p):
            z = z + F.gelu(c(F.pad(z, (p, 0))))
        return z.transpose(1, 2)


class SeqFusion(nn.Module):
    def __init__(self, dims, use_img, fusion, temporal, aux=False, drop=0.1):
        super().__init__()
        self.dims, self.use_img, self.fusion, self.temporal = dims, use_img, fusion, temporal
        self.cnn = CNN() if use_img else None
        M = len(dims) + (1 if use_img else 0)
        if fusion == "early":
            self.tab = nn.Sequential(nn.Linear(sum(dims), D), nn.GELU()) if dims else None
            k = (1 if use_img else 0) + (1 if dims else 0)
            self.mix = nn.Sequential(nn.Linear(k * D, D), nn.GELU())
        else:
            self.enc = nn.ModuleList([nn.Sequential(nn.Linear(p, D), nn.GELU()) for p in dims])
            if fusion == "concat":
                self.mix = nn.Sequential(nn.Linear(M * D, D), nn.GELU())
            elif fusion == "gmu":
                self.gate = nn.Linear(M * D, M)
            elif fusion == "attn":
                self.memb = nn.Parameter(torch.randn(M, D) * 0.1)
                self.att = nn.MultiheadAttention(D, 4, batch_first=True)
                self.ln = nn.LayerNorm(D)
        self.inp = nn.Linear(D + 1, D)
        if temporal == "gru":
            self.rnn = nn.GRU(D, D, batch_first=True)
        elif temporal == "lstm":
            self.rnn = nn.LSTM(D, D, batch_first=True)
        elif temporal == "tcn":
            self.rnn = CausalTCN(D)
        elif temporal == "tf":
            self.pos = nn.Linear(1, D)
            self.rnn = nn.TransformerEncoder(nn.TransformerEncoderLayer(D, 4, 64, dropout=drop, batch_first=True), 2)
        self.drop = nn.Dropout(drop)
        self.head = nn.Sequential(nn.Linear(D, 16), nn.GELU(), nn.Linear(16, 1))
        self.aux = nn.Linear(D, 1) if aux else None
        self.weights = None

    def step_embed(self, img, blocks):
        es = []
        if self.use_img:
            es.append(self.cnn(img))
        if self.fusion == "early":
            if blocks:
                es.append(self.tab(torch.cat(blocks, 1)))
            return self.mix(torch.cat(es, 1))
        es += [e(b) for e, b in zip(self.enc, blocks)]
        if self.fusion == "concat":
            return self.mix(torch.cat(es, 1))
        H = torch.stack(es, 1)                                          # T, M, D
        if self.fusion == "gmu":
            z = torch.softmax(self.gate(torch.cat(es, 1)), -1)
            self.weights = z.detach()
            return (z.unsqueeze(-1) * torch.tanh(H)).sum(1)
        if self.fusion == "attn":
            Hm = H + self.memb
            o, w = self.att(Hm, Hm, Hm, need_weights=True, average_attn_weights=True)
            self.weights = w.detach().mean(1)                          # T, M: muc chu y nhan duoc
            return self.ln(o + Hm).mean(1)
        raise ValueError(self.fusion)

    def forward(self, img, blocks, t):
        e = self.step_embed(img, blocks)
        x = self.inp(torch.cat([e, (t / S).unsqueeze(-1)], 1)).unsqueeze(0)  # 1, T, D
        if self.temporal in ("gru", "lstm"):
            x, _ = self.rnn(x)
        elif self.temporal == "tcn":
            x = self.rnn(x)
        elif self.temporal == "tf":
            T = x.shape[1]
            x = x + self.pos((t / S).view(1, T, 1))
            mask = torch.triu(torch.full((T, T), float("-inf")), 1)
            x = self.rnn(x, mask=mask)
        h = self.drop(x[0])
        return self.head(h).squeeze(-1), (self.aux(h).squeeze(-1) if self.aux is not None else None)


# ---------------------------------------------------------------- train / predict cho 1 fold
def seqs(df, imgs, blocks, idx_rows):
    """Tach thanh tung qua: list (img tensor, [block tensors], t, y, lb, event, firm)."""
    out = []
    sub = df.iloc[idx_rows]
    for uid, ii in sub.groupby("fruit_uid", sort=True).indices.items():
        rows = idx_rows[ii]
        rows = rows[np.argsort(df["t_h"].to_numpy()[rows])]
        out.append(dict(uid=uid, rows=rows,
                        img=torch.tensor(imgs[rows]) if imgs is not None else None,
                        blocks=[torch.tensor(b[rows], dtype=torch.float32) for b in blocks],
                        t=torch.tensor(df["t_h"].to_numpy(float)[rows], dtype=torch.float32),
                        y=torch.tensor(np.nan_to_num(df["y"].to_numpy(float)[rows]), dtype=torch.float32),
                        lb=torch.tensor(df["y_lb"].to_numpy(float)[rows], dtype=torch.float32),
                        ev=bool(df["event"].to_numpy()[rows][0]),
                        firm=torch.tensor(df["firm_tgt"].to_numpy(float)[rows], dtype=torch.float32)))
    return out


EMB_CACHE = {}


def fold_embedding(df, imgs, tr_rows, key, cache_dir, epochs=20):
    """Giai doan 1 (cho fusion voi embedding dong bang): CNN theo frame (khong mo hinh thoi gian) train tren cac qua
    train cua fold; tra embedding 32 chieu cho MOI frame. Luu cache theo fold."""
    f = Path(cache_dir) / f"emb_{key}.npy"
    if f.exists():
        return np.load(f)
    c = dict(mods=[], fusion="concat", temporal="none", img=True, epochs=epochs)
    torch.manual_seed(0); np.random.seed(0)
    Tbar = float(df.iloc[tr_rows].query("event").groupby("fruit_uid")["life_h"].first().mean())
    trs = seqs(df, imgs, [], tr_rows)
    net = SeqFusion([], True, "concat", "none")
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * len(trs))
    for ep in range(epochs):
        net.train()
        for k in np.random.permutation(len(trs)):
            s_ = trs[k]; img = s_["img"].float() / 255.0
            if np.random.rand() < 0.5:
                img = img.flip(-1)
            o, _ = net(img, [], s_["t"]); r = S * F.softplus((Tbar - s_["t"]) / S + o)
            loss = F.huber_loss(r / S, s_["y"] / S, delta=0.5) if s_["ev"] else (F.relu(s_["lb"] - r) / S).pow(2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    net.eval()
    with torch.no_grad():
        E = np.concatenate([net.cnn(torch.tensor(imgs[i:i + 512]).float() / 255.0).numpy() for i in range(0, len(imgs), 512)])
    np.save(f, E)
    return E


def run_fold(cfg, df, imgs, blocks_all, tr_rows, te_rows, seeds):
    if cfg["img"] == "frozen":
        E = fold_embedding(df, imgs, tr_rows, cfg["fold_key"], cfg["cache_dir"])
        cfg = dict(cfg, img=False); blocks_all = [E] + list(blocks_all)
    Tbar = float(df.iloc[tr_rows].query("event").groupby("fruit_uid")["life_h"].first().mean())
    blocks = []
    for B in blocks_all:
        pre = Pre().fit(B[tr_rows]); blocks.append(pre.transform(B).astype(np.float32))
    trs = seqs(df, imgs if cfg["img"] else None, blocks, tr_rows)
    tes = seqs(df, imgs if cfg["img"] else None, blocks, te_rows)
    dims = [b.shape[1] for b in blocks]
    epochs = cfg.get("epochs", 40 if cfg["img"] else 60)
    preds, wts = [], []
    for sd in seeds:
        torch.manual_seed(sd); np.random.seed(sd)
        net = SeqFusion(dims, cfg["img"], cfg["fusion"], cfg["temporal"], aux=cfg.get("aux", False))
        opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-3)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * len(trs))
        for ep in range(epochs):
            net.train()
            for k in np.random.permutation(len(trs)):
                s = trs[k]
                img = s["img"].float() / 255.0 if s["img"] is not None else None
                if img is not None and np.random.rand() < 0.5:
                    img = img.flip(-1)
                o, a = net(img, s["blocks"], s["t"])
                r = S * F.softplus((Tbar - s["t"]) / S + o)
                if s["ev"]:
                    loss = F.huber_loss(r / S, s["y"] / S, delta=0.5)
                else:
                    loss = (F.relu(s["lb"] - r) / S).pow(2).mean()
                if a is not None:
                    loss = loss + 0.5 * F.mse_loss(a, s["firm"])
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step()
        net.eval()
        with torch.no_grad():
            p = {}
            for s in tes:
                img = s["img"].float() / 255.0 if s["img"] is not None else None
                o, _ = net(img, s["blocks"], s["t"])
                p[s["uid"]] = (s["rows"], (S * F.softplus((Tbar - s["t"]) / S + o)).numpy())
                if net.weights is not None:
                    wts.append(net.weights.mean(0).numpy())
            preds.append(p)
    out = {}
    for uid in preds[0]:
        out[uid] = (preds[0][uid][0], np.mean([p[uid][1] for p in preds], 0))
    return out, (np.mean(wts, 0).tolist() if wts else None)


def suite(name):
    C = []
    add = lambda mods, fusion, temporal, img=True, **kw: C.append(dict(mods=mods, fusion=fusion, temporal=temporal, img=img, **kw))
    if name in ("main", "all"):
        # 1) CNN + mo hinh thoi gian, anh + RGB + nhiet, fusion concat
        for tm in ["gru", "lstm", "tcn", "tf", "none"]:
            add(["rgb", "thermal"], "concat", tm)
        # 2) kieu fusion (GRU)
        for fu in ["early", "gmu", "attn"]:
            add(["rgb", "thermal"], fu, "gru")
        # 3) to hop du lieu (GRU, concat)
        for mods in ([], ["rgb"], ["thermal"], ["rgb", "thermal", "env"], ["rgb", "thermal", "firm"], ["rgb", "thermal", "env", "firm"]):
            add(mods, "concat", "gru")
        # 4) khong anh: chuoi dac trung
        for mods, fu in ((["rgb", "thermal"], "concat"), (["rgb", "thermal"], "attn"), (["rgb", "thermal", "env"], "attn"),
                         (["rgb", "thermal", "env", "firm"], "attn")):
            add(mods, fu, "gru", img=False)
        # 5) nhan phu do cung
        add(["rgb", "thermal"], "concat", "gru", aux=True)
    if name in ("e2e",):
        # CNN + mo hinh thoi gian hoc dau-cuoi (dat): 20 epoch
        for tm, fu in (("lstm", "concat"), ("lstm", "gmu"), ("tcn", "concat"), ("tf", "concat"), ("none", "concat")):
            add(["rgb", "thermal"], fu, tm, epochs=20)
    if name in ("frozen",):
        # sweep rong tren embedding CNN dong bang (giai doan 1 theo fold) + dac trung
        mod_sets = (["rgb", "thermal"], ["rgb"], ["thermal"], [], ["rgb", "thermal", "env"], ["rgb", "thermal", "firm"],
                    ["rgb", "thermal", "env", "firm"])
        for tm in ["gru", "lstm", "tcn", "tf", "none"]:
            for fu in ["early", "concat", "gmu", "attn"]:
                add(["rgb", "thermal"], fu, tm, img="frozen")
        # (GRU tren CPU cham ~15 lan LSTM o cai dat nay -> sweep to hop du lieu dung LSTM)
        for mods in mod_sets[1:]:
            for fu in ["concat", "gmu"]:
                add(mods, fu, "lstm", img="frozen")
        for mods in (["rgb", "thermal"], ["rgb", "thermal", "env"], ["rgb", "thermal", "env", "firm"]):
            for fu in ["concat", "gmu", "attn"]:
                for tm in ["lstm", "tcn"]:
                    add(mods, fu, tm, img=False)
    if name in ("attn", "all"):
        for mods in (["rgb", "thermal", "env"], ["rgb", "thermal", "env", "firm"]):
            add(mods, "attn", "gru")
        add(["rgb", "thermal"], "attn", "tf")
        add(["rgb", "thermal"], "gmu", "tcn")
    return C


def cname(c):
    mods = (["img"] if c["img"] is True else (["imgemb"] if c["img"] == "frozen" else [])) + c["mods"]
    return f"seq {c['temporal']} {c['fusion']} {'+'.join(mods)}+time" + (" +aux-firm" if c.get("aux") else "") + (f" s{c['seeds']}" if c.get("seeds") else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--suite", default="main")
    ap.add_argument("--only", default="")
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--part", default="0/1", help="k/n: chi chay cau hinh thu i voi i % n == k")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ds = pd.read_csv(ROOT / "data/processed/dataset.csv", low_memory=False)
    d, feats = prepare(ds)
    g = subsample(d, 30).reset_index(drop=True)
    g["firm_tgt"] = firm_target(g)
    imgs = load_images(g, a.crops)
    fruits = sorted(g["fruit_uid"].unique())
    seeds = [int(x) for x in a.seeds.split(",")]
    rows, perf, allp, W = [], [], [], {}
    done = set()
    if (out / "summary.csv").exists():                   # tiep tuc neu bi ngat
        prev = pd.read_csv(out / "summary.csv"); rows = prev.to_dict("records"); done = set(prev["name"])
        perf = [pd.read_csv(out / "per_fruit.csv")]; allp = [pd.read_csv(out / "predictions.csv.gz")]
    k_, n_ = map(int, a.part.split("/"))
    for i_, c in enumerate(suite(a.suite)):
        name = cname(c)
        if i_ % n_ != k_:
            continue
        if a.only not in name or name in done:
            continue
        t0 = time.time()
        blocks_all = [g[feats[m]].to_numpy(float) for m in c["mods"]]
        P = []
        for f in fruits:
            tr_rows = np.nonzero((g["fruit_uid"] != f).to_numpy())[0]; te_rows = np.nonzero((g["fruit_uid"] == f).to_numpy())[0]
            c2 = dict(c, fold_key=f.split("/")[-1], cache_dir=str(out.parent / "seq_emb_cache"))
            pr, w = run_fold(c2, g, imgs, blocks_all, tr_rows, te_rows, seeds)
            for uid, (rr, p) in pr.items():
                o = g.iloc[rr][["fruit_uid", "time", "t_h", "event", "y", "y_lb", "life_h"]].copy(); o["pred"] = p; P.append(o)
            if w is not None:
                W.setdefault(name, []).append(w)
        P = pd.concat(P, ignore_index=True); P["t_abs"] = P["t_h"]; P["T_abs"] = P["life_h"]
        summ, per = summarize(P)
        summ.update(name=name, model="seq_" + c["temporal"], mods="+".join((["img"] if c["img"] else []) + c["mods"]),
                    fusion=c["fusion"], sec=round(time.time() - t0, 1))
        rows.append(summ); per["name"] = name; perf.append(per); P["name"] = name; allp.append(P)
        print(f"{name:<55} RMSE {summ['rmse_h']:6.1f}  MAE {summ['mae_h']:6.1f}  C {summ['c_index_landmark']:.3f}  "
              f"LB {summ.get('lb_satisfied', np.nan):.2f}  ({summ['sec']}s)", flush=True)
        pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)
        pd.concat(perf).to_csv(out / "per_fruit.csv", index=False)
        pd.concat(allp).to_csv(out / "predictions.csv.gz", index=False)
        json.dump({k: np.mean(v, 0).tolist() for k, v in W.items()}, open(out / "fusion_weights.json", "w"), indent=1)


if __name__ == "__main__":
    main()
