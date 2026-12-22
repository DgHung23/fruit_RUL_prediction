"""Vong 4: phan tich muc lan at giua cac phuong thuc va thu nhieu cach token hoa + fusion (LOFO).

Moi frame (luoi 30 phut) duoc bieu dien thanh tap token roi qua Transformer nho (2 lop, d=32, token CLS):
  concat : khong token, MLP tren vector noi (doi chung, giong MLP early fusion)
  mt     : 1 token / phuong thuc (embedding anh CNN dong bang theo fold, rgb, thermal, env, [firm]) + token thoi gian
  ft     : 1 token / dac trung vo huong (FT-Transformer: x_j w_j + b_j) + embedding loai phuong thuc
  hier   : ft trong tung phuong thuc -> attention noi bo + mean pool -> token phuong thuc -> attention giua phuong thuc
  mt+hist: mt + token lich su 24 h cua thermal / env (6 patch x 4 h, kieu PatchTST)
  ... + modality dropout (bo ngau nhien token cua mot phuong thuc khi train) va LayerNorm theo token (can bang do lon)
Phan tich: (1) so chieu va do lon (chuan L2) cua tung khoi; (2) bo tung phuong thuc luc test (mask token / dat ve 0) ->
tang RMSE; (3) phan chu y token CLS danh cho tung phuong thuc (lop cuoi).
Dau ra cung metrics voi run_benchmark.py.

  python scripts/run_tokens.py --out experiments/2026-12-20_tokens --emb-cache experiments/seq_emb_cache
"""
from __future__ import annotations
import argparse, json, os, sys, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
warnings.filterwarnings("ignore")
from fruit_rul.benchmark.features import prepare, subsample
from fruit_rul.benchmark.metrics import summarize
from run_benchmark import Pre

S, D = 100.0, 32
torch.set_num_threads(int(os.environ.get("TT", "1")))


def hist_patches(df, X, L=48, P=6):
    """Lich su 24 h (48 buoc 30 phut) -> P patch trung binh, moi patch 8 buoc. Tra (n, P, p)."""
    X = np.asarray(X, np.float32); out = np.empty((len(df), P, X.shape[1]), np.float32); k = L // P
    for uid, idx in df.groupby("fruit_uid", sort=False).indices.items():
        idx = idx[np.argsort(df["t_h"].to_numpy()[idx])]
        Xi = np.concatenate([np.repeat(X[idx][:1], L - 1, 0), X[idx]], 0)
        for j, row in enumerate(idx):
            out[row] = Xi[j:j + L].reshape(P, k, -1).mean(1)
    return out


class Block(nn.Module):
    def __init__(self, d=D, h=4, drop=0.1):
        super().__init__()
        self.att = nn.MultiheadAttention(d, h, dropout=drop, batch_first=True)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * d, d))
        self.w = None

    def forward(self, x, pad=None):
        h = self.n1(x)
        o, w = self.att(h, h, h, key_padding_mask=pad, need_weights=True, average_attn_weights=True)
        self.w = w.detach()
        x = x + o
        return x + self.ff(self.n2(x))


class TokNet(nn.Module):
    """blocks: list ten phuong thuc theo thu tu; dims: so chieu; hist: list ten phuong thuc co token lich su."""
    def __init__(self, scheme, names, dims, hist, tok_ln=True):
        super().__init__()
        self.scheme, self.names, self.dims, self.hist, self.tok_ln = scheme, names, dims, hist, tok_ln
        M = len(names)
        if scheme == "concat":
            self.mlp = nn.Sequential(nn.Linear(sum(dims) + 1, 64), nn.GELU(), nn.Dropout(0.1), nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 1))
            return
        self.typ = nn.Parameter(torch.randn(M + 2, D) * 0.1)            # + time + cls
        self.cls = nn.Parameter(torch.randn(1, 1, D) * 0.1)
        self.tproj = nn.Linear(1, D)
        if scheme in ("mt", "mt+hist"):
            self.proj = nn.ModuleList([nn.Linear(p, D) for p in dims])
        if scheme in ("ft", "hier"):
            self.fw = nn.ParameterList([nn.Parameter(torch.randn(p, D) * 0.1) for p in dims])
            self.fb = nn.ParameterList([nn.Parameter(torch.zeros(p, D)) for p in dims])
        if scheme == "hier":
            self.inner = Block(); self.mln = nn.LayerNorm(D)
        if scheme == "mt+hist":
            self.hproj = nn.ModuleList([nn.Linear(dims[names.index(m)], D) for m in hist])
            self.hpos = nn.Parameter(torch.randn(6, D) * 0.1)
        self.ln = nn.LayerNorm(D)
        self.blocks = nn.ModuleList([Block(), Block()])
        self.uni = nn.ModuleList([nn.Linear(D, 1) for _ in range(M)])   # dau du doan rieng cho tung phuong thuc
        self.head = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 16), nn.GELU(), nn.Linear(16, 1))

    def tokens(self, xs, hs, t):
        """Tra tokens (B, N, D) va owner (N,) = chi so phuong thuc cua moi token (-1 time, -2 cls)."""
        B = t.shape[0]; T, own = [], []
        norm = self.ln if self.tok_ln else (lambda z: z)
        if self.scheme in ("mt", "mt+hist"):
            for m, (pr, x) in enumerate(zip(self.proj, xs)):
                T.append(norm(pr(x)).unsqueeze(1) + self.typ[m]); own.append(m)
        elif self.scheme == "ft":
            for m, x in enumerate(xs):
                tok = x.unsqueeze(-1) * self.fw[m] + self.fb[m]
                T.append(norm(tok) + self.typ[m]); own += [m] * x.shape[1]
        elif self.scheme == "hier":
            for m, x in enumerate(xs):
                tok = norm(x.unsqueeze(-1) * self.fw[m] + self.fb[m]) + self.typ[m]
                T.append(self.mln(self.inner(tok).mean(1)).unsqueeze(1) + self.typ[m]); own.append(m)
        if self.scheme == "mt+hist":
            for j, (m, pr) in enumerate(zip(self.hist, self.hproj)):
                mi = self.names.index(m)
                T.append(norm(pr(hs[j])) + self.hpos + self.typ[mi]); own += [mi] * 6
        T.append(self.tproj((t / S).unsqueeze(-1)).unsqueeze(1) + self.typ[-2]); own.append(-1)
        T.insert(0, self.cls.expand(B, 1, D) + self.typ[-1]); own.insert(0, -2)
        return torch.cat(T, 1), torch.tensor(own)

    def forward(self, xs, hs, t, drop_mods=None):
        """drop_mods: (B, M) bool, True = bo phuong thuc do cho mau do."""
        if self.scheme == "concat":
            if drop_mods is not None:
                xs = [x * (~drop_mods[:, m:m + 1]).float() for m, x in enumerate(xs)]
            return self.mlp(torch.cat(xs + [(t / S).unsqueeze(-1)], 1)).squeeze(-1)
        tok, own = self.tokens(xs, hs, t)
        pad = None
        if drop_mods is not None:
            pad = torch.zeros(tok.shape[0], tok.shape[1], dtype=torch.bool)
            for m in range(drop_mods.shape[1]):
                pad[:, own == m] = drop_mods[:, m:m + 1]
        for b in self.blocks:
            tok = b(tok, pad)
        self.own = own
        self.uni_out = [hd(tok[:, own == m].mean(1)).squeeze(-1) for m, hd in enumerate(self.uni)]
        return self.head(tok[:, 0]).squeeze(-1)


def fit_predict(cfg, g, blocks, hblocks, tr, te, seeds, names):
    ev = g["event"].to_numpy(bool)
    Tbar = float(g.iloc[tr][ev[tr]].groupby("fruit_uid")["life_h"].first().mean())
    tt = lambda a: torch.tensor(a, dtype=torch.float32)
    t = tt(g["t_h"].to_numpy(float)); y = tt(np.nan_to_num(g["y"].to_numpy(float))); lb = tt(g["y_lb"].to_numpy(float))
    e = torch.tensor(ev); w = tt(1.0 / g["fruit_uid"].map(g.iloc[tr]["fruit_uid"].value_counts()).fillna(1).to_numpy(float))
    X = [tt(b) for b in blocks]; H = [tt(h) for h in hblocks]
    M = len(names); res = {"pred": [], "abl": {m: [] for m in names}, "att": []}
    for sd in seeds:
        torch.manual_seed(sd); np.random.seed(sd)
        net = TokNet(cfg["scheme"], names, [b.shape[1] for b in blocks], cfg.get("hist", []), cfg.get("tok_ln", True))
        opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
        ep, bs = cfg.get("epochs", {"ft": 20, "hier": 30}.get(cfg["scheme"], 60)), 256
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=ep * ((len(tr) + bs - 1) // bs))
        for _ in range(ep):
            net.train()
            for b in np.array_split(np.random.permutation(tr), max(1, len(tr) // bs)):
                b = torch.tensor(b)
                dm = None
                if cfg.get("mdrop", 0) > 0:
                    dm = torch.rand(len(b), M) < cfg["mdrop"]
                    dm[dm.all(1)] = False
                o = net([x[b] for x in X], [h[b] for h in H], t[b], dm)
                r = S * F.softplus((Tbar - t[b]) / S + o)
                eb = e[b]; loss = torch.zeros(())
                if eb.any():
                    loss = loss + (w[b][eb] * F.huber_loss(r[eb] / S, y[b][eb] / S, reduction="none", delta=0.5)).sum() / w[b].sum()
                if (~eb).any():
                    loss = loss + (w[b][~eb] * (F.relu(lb[b][~eb] - r[~eb]) / S) ** 2).sum() / w[b].sum()
                if cfg.get("aux_uni", 0) > 0:
                    # moi phuong thuc tu du doan RUL tu token cua chinh no (buoc moi nhanh phai mang thong tin)
                    lu = []
                    for om in net.uni_out:
                        ru = S * F.softplus((Tbar - t[b]) / S + om)
                        l_ = torch.zeros(())
                        if eb.any():
                            l_ = l_ + (w[b][eb] * F.huber_loss(ru[eb] / S, y[b][eb] / S, reduction="none", delta=0.5)).sum() / w[b].sum()
                        if (~eb).any():
                            l_ = l_ + (w[b][~eb] * (F.relu(lb[b][~eb] - ru[~eb]) / S) ** 2).sum() / w[b].sum()
                        lu.append(l_)
                    loss = loss + cfg["aux_uni"] * torch.stack(lu).mean()
                opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        net.eval(); te_t = torch.tensor(te)
        with torch.no_grad():
            pred = lambda dm=None: (S * F.softplus((Tbar - t[te_t]) / S + net([x[te_t] for x in X], [h[te_t] for h in H], t[te_t], dm))).numpy()
            res["pred"].append(pred())
            if cfg["scheme"] != "concat":
                wl = net.blocks[-1].w[:, 0, :]                      # chu y tu CLS (lop cuoi)
                own = net.own
                res["att"].append([float(wl[:, own == m].sum(1).mean()) for m in range(M)] + [float(wl[:, own == -1].sum(1).mean())])
            for m, nm in enumerate(names):
                dm = torch.zeros(len(te), M, dtype=torch.bool); dm[:, m] = True
                res["abl"][nm].append(pred(dm))
    return res


def suite(name):
    C = []
    add = lambda n, **kw: C.append(dict(name=n, **kw))
    full = ["img", "rgb", "thermal", "env"]
    if name in ("main", "all"):
        add("concat MLP (doi chung)", scheme="concat", mods=full)
        add("concat MLP + modality dropout", scheme="concat", mods=full, mdrop=0.3)
        add("modality tokens", scheme="mt", mods=full)
        add("modality tokens, no token LayerNorm", scheme="mt", mods=full, tok_ln=False)
        add("modality tokens + modality dropout", scheme="mt", mods=full, mdrop=0.3)
        add("feature tokens", scheme="ft", mods=full)
        add("feature tokens + modality dropout", scheme="ft", mods=full, mdrop=0.3)
        add("hierarchical tokens", scheme="hier", mods=full)
        add("hierarchical tokens + modality dropout", scheme="hier", mods=full, mdrop=0.3)
        add("modality + history patch tokens (thermal, env)", scheme="mt+hist", mods=full, hist=["thermal", "env"])
        add("modality + history patch tokens + modality dropout", scheme="mt+hist", mods=full, hist=["thermal", "env"], mdrop=0.3)
        add("modality + history patch tokens (rgb, thermal, env)", scheme="mt+hist", mods=full, hist=["rgb", "thermal", "env"])
        add("modality tokens, +firm", scheme="mt", mods=full + ["firm"])
        add("hierarchical tokens, +firm", scheme="hier", mods=full + ["firm"])
        # khi khong co anh: nhiet / moi truong co duoc dung nhieu hon?
        add("modality tokens, no image", scheme="mt", mods=["rgb", "thermal", "env"])
        add("hierarchical tokens, no image", scheme="hier", mods=["rgb", "thermal", "env"])
        add("modality + history tokens, thermal+env only", scheme="mt+hist", mods=["thermal", "env"], hist=["thermal", "env"])
        add("hierarchical tokens, thermal+env only", scheme="hier", mods=["thermal", "env"])
    if name == "extra":
        add("modality tokens + unimodal auxiliary losses", scheme="mt", mods=full, aux_uni=0.5)
        add("modality tokens + unimodal aux + modality dropout", scheme="mt", mods=full, aux_uni=0.5, mdrop=0.3)
        add("modality + history tokens + unimodal aux", scheme="mt+hist", mods=full, hist=["thermal", "env"], aux_uni=0.5)
        add("modality tokens, img+rgb+thermal (no env)", scheme="mt", mods=["img", "rgb", "thermal"])
        add("concat MLP, img+rgb+thermal (no env)", scheme="concat", mods=["img", "rgb", "thermal"])
        add("concat MLP, img+rgb (no thermal, env)", scheme="concat", mods=["img", "rgb"])
    return C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--emb-cache", required=True)
    ap.add_argument("--suite", default="main")
    ap.add_argument("--part", default="0/1")
    ap.add_argument("--seeds", default="0,1")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    d, feats = prepare(pd.read_csv(ROOT / "data/processed/dataset.csv", low_memory=False))
    g = subsample(d, 30).reset_index(drop=True)
    fruits = sorted(g["fruit_uid"].unique()); seeds = [int(x) for x in a.seeds.split(",")]
    emb = {f: np.load(Path(a.emb_cache) / f"emb_{f.split('/')[-1]}.npy") for f in fruits}
    assert all(len(v) == len(g) for v in emb.values())
    k_, n_ = map(int, a.part.split("/"))
    rows, perf, allp, ana = [], [], [], {}
    for i_, c in enumerate(suite(a.suite)):
        if i_ % n_ != k_:
            continue
        t0 = time.time(); P = []; abl = {m: [] for m in c["mods"]}; att = []; stats = None
        for f in fruits:
            tr = np.nonzero((g["fruit_uid"] != f).to_numpy())[0]; te = np.nonzero((g["fruit_uid"] == f).to_numpy())[0]
            blocks = []
            for m in c["mods"]:
                B = emb[f] if m == "img" else g[feats[m]].to_numpy(float)
                blocks.append(Pre().fit(B[tr]).transform(B).astype(np.float32))
            if stats is None:   # do lon cua tung khoi sau chuan hoa (fold dau)
                stats = {m: dict(dim=int(b.shape[1]), l2=float(np.linalg.norm(b[tr], axis=1).mean())) for m, b in zip(c["mods"], blocks)}
            hb = [hist_patches(g, blocks[c["mods"].index(m)]) for m in c.get("hist", [])]
            r = fit_predict(c, g, blocks, hb, tr, te, seeds, c["mods"])
            o = g.iloc[te][["fruit_uid", "time", "t_h", "event", "y", "y_lb", "life_h"]].copy()
            o["pred"] = np.mean(r["pred"], 0)
            for m in c["mods"]:
                o[f"abl_{m}"] = np.mean(r["abl"][m], 0)
            P.append(o)
            if r["att"]:
                att.append(np.mean(r["att"], 0))
        P = pd.concat(P, ignore_index=True); P["t_abs"] = P["t_h"]; P["T_abs"] = P["life_h"]
        summ, per = summarize(P)
        dab = {}
        for m in c["mods"]:
            s_m, _ = summarize(P.assign(pred=P[f"abl_{m}"]))
            dab[m] = round(s_m["rmse_h"] - summ["rmse_h"], 2)
        ana[c["name"]] = dict(block_stats=stats, ablation_delta_rmse=dab,
                              cls_attention=(dict(zip(c["mods"] + ["time"], np.round(np.mean(att, 0), 3).tolist())) if att else None))
        summ.update(name="tok " + c["name"], model="tok_" + c["scheme"], mods="+".join(c["mods"]), fusion=c["scheme"], sec=round(time.time() - t0, 1))
        rows.append(summ); per["name"] = summ["name"]; perf.append(per); P["name"] = summ["name"]
        allp.append(P[["fruit_uid", "time", "t_h", "event", "y", "y_lb", "life_h", "pred", "t_abs", "T_abs", "name"]])
        print(f"{c['name']:<55} RMSE {summ['rmse_h']:6.1f}  MAE {summ['mae_h']:6.1f}  C {summ['c_index_landmark']:.3f}  "
              f"LB {summ.get('lb_satisfied', np.nan):.2f}  dRMSE-ablate {dab}  att {ana[c['name']]['cls_attention']}  ({summ['sec']}s)", flush=True)
        pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)
        pd.concat(perf).to_csv(out / "per_fruit.csv", index=False)
        pd.concat(allp).to_csv(out / "predictions.csv.gz", index=False)
        json.dump(ana, open(out / "dominance.json", "w"), indent=1)


if __name__ == "__main__":
    main()
