"""Mo hinh cho benchmark RUL (sklearn / scikit-survival / tu viet), moi mo hinh co cung giao dien:

    m = Model(**kw); m.fit(Xtr, tr); pred = m.predict(Xte, te)

- X: ma tran dac trung (da impute + chuan hoa theo fold, xem run_benchmark.Pre).
- tr/te: DataFrame cung so dong voi X, co cot t_h, y (NaN neu bi kiem duyet), y_lb, event, life_h, fruit_uid.
- predict tra RUL du doan (gio), >= 0.

Cac dang muc tieu (target) cho hoi quy:
  rul  : hoc truc tiep RUL (chi dung frame cua qua co su kien)
  life : hoc tong tuoi tho T, RUL = max(T_hat - t, 0)
  frac : hoc ty le tuoi tho da dung f = t / T (khong phu thuoc thang do), RUL = t (1 - f) / f
Mo hinh song con (survival) dung ca qua bi kiem duyet: moi frame la mot "landmark" voi thoi gian con lai
= RUL (su kien) hoac can duoi (kiem duyet); du doan = trung vi phan bo thoi gian con lai.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln

EPS = 1e-6


# ---------------------------------------------------------------- baselines chi dung thoi gian
class MeanLifeBaseline:
    """RUL = trung binh tuoi tho cac qua co su kien trong tap train - thoi gian da troi qua."""
    uses_censored = False

    def fit(self, X, tr):
        life = tr[tr["event"]].groupby("fruit_uid")["life_h"].first()
        self.T = float(life.mean())
        return self

    def predict(self, X, te):
        return np.maximum(self.T - te["t_h"].to_numpy(), 0.0)


def weibull_mle(T, E):
    """MLE Weibull (k, lam) voi du lieu kiem duyet phai. T > 0, E bool."""
    T = np.asarray(T, float); E = np.asarray(E, bool)

    def nll(p):
        k, lam = np.exp(p)
        z = T / lam
        return -(np.sum(E * (np.log(k / lam) + (k - 1) * np.log(z))) - np.sum(z ** k))
    r = minimize(nll, x0=[np.log(2.0), np.log(T.mean())], method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-8, "maxiter": 4000})
    return tuple(np.exp(r.x))


class WeibullTimeBaseline:
    """Phan bo tuoi tho Weibull (MLE, co kiem duyet) tren cac qua train; RUL = trung vi thoi gian con lai
    co dieu kien da song den t: r = lam ((t/lam)^k + ln2)^(1/k) - t."""
    uses_censored = True

    def fit(self, X, tr):
        g = tr.groupby("fruit_uid").agg(T=("life_h", "first"), E=("event", "first"))
        self.k, self.lam = weibull_mle(g["T"], g["E"])
        return self

    def predict(self, X, te):
        t = te["t_h"].to_numpy()
        return self.lam * ((t / self.lam) ** self.k + np.log(2)) ** (1 / self.k) - t


# ---------------------------------------------------------------- hoi quy chung cho 3 dang muc tieu
class TargetRegressor:
    uses_censored = False

    def __init__(self, est, target="rul", cap_h=None):
        self.est, self.target, self.cap_h = est, target, cap_h

    def _y(self, tr):
        if self.target == "rul":
            y = tr["y"].to_numpy()
            return np.minimum(y, self.cap_h) if self.cap_h else y
        if self.target == "life":
            return tr["life_h"].to_numpy()
        if self.target == "frac":
            return np.clip(tr["t_h"].to_numpy() / tr["life_h"].to_numpy(), 0, 1)
        raise ValueError(self.target)

    def fit(self, X, tr):
        m = tr["event"].to_numpy()
        self.est.fit(X[m], self._y(tr[m]))
        return self

    def predict(self, X, te):
        p = self.est.predict(X)
        t = te["t_h"].to_numpy()
        if self.target == "rul":
            return np.maximum(p, 0.0)
        if self.target == "life":
            return np.maximum(p - t, 0.0)
        f = np.clip(p, 0.05, 0.995)
        return t * (1 - f) / f


class ResidualOnBaseline:
    """Lai giua mo hinh thoi gian va du lieu: du doan = baseline Weibull(t) + hieu chinh hoc tu dac trung
    (hoc phan du y - baseline tren qua co su kien). Neu dac trung khong co thong tin, hieu chinh -> 0."""
    uses_censored = True

    def __init__(self, est, shrink=1.0):
        self.est, self.shrink = est, shrink

    def fit(self, X, tr):
        self.base = WeibullTimeBaseline().fit(None, tr)
        m = tr["event"].to_numpy()
        res = tr["y"].to_numpy()[m] - self.base.predict(None, tr[m])
        self.est.fit(X[m], res)
        return self

    def predict(self, X, te):
        return np.maximum(self.base.predict(None, te) + self.shrink * self.est.predict(X), 0.0)


# ---------------------------------------------------------------- song con (survival), landmark
def _surv_y(tr):
    from sksurv.util import Surv
    dur = np.where(tr["event"], tr["y"], tr["y_lb"]).astype(float)
    return Surv.from_arrays(event=tr["event"].to_numpy(bool), time=np.maximum(dur, 0.25))


def _median_from_sf(sfs, tmax):
    out = np.empty(len(sfs))
    for i, sf in enumerate(sfs):
        x, s = sf.x, sf(sf.x)
        idx = np.nonzero(s <= 0.5)[0]
        out[i] = x[idx[0]] if len(idx) else tmax
    return out


class SksurvLandmark:
    uses_censored = True

    def __init__(self, est):
        self.est = est

    def fit(self, X, tr):
        y = _surv_y(tr)
        self.tmax = float(y["time"].max())
        self.est.fit(X, y)
        return self

    def predict(self, X, te):
        return _median_from_sf(self.est.predict_survival_function(X), self.tmax)


class WeibullAFT:
    """log T = x.b + b0 + s W, W ~ Gumbel(min) (Weibull AFT), phat L2; du lieu kiem duyet phai.
    Landmark: T = thoi gian con lai tu frame. Du doan trung vi = exp(x.b + b0) (ln 2)^s."""
    uses_censored = True

    def __init__(self, l2=1.0):
        self.l2 = l2

    def fit(self, X, tr):
        dur = np.maximum(np.where(tr["event"], tr["y"], tr["y_lb"]).astype(float), 0.25)
        E = tr["event"].to_numpy(float)
        lt = np.log(dur); n, p = X.shape

        def f(w):
            b0, ls, b = w[0], w[1], w[2:]
            s = np.exp(ls)
            z = (lt - b0 - X @ b) / s
            ez = np.exp(np.clip(z, -50, 50))
            ll = E * (z - ls) - ez
            # gradient
            dz = E - ez                              # d ll / d z
            gb0 = -np.sum(dz) / s
            gb = -(X.T @ dz) / s
            gls = np.sum(dz * (-z)) - np.sum(E)
            obj = -np.sum(ll) / n + 0.5 * self.l2 * np.sum(b ** 2)
            g = np.concatenate([[-gb0 / n], [-gls / n], -gb / n + self.l2 * b])
            return obj, g
        w0 = np.zeros(p + 2); w0[0] = lt.mean(); w0[1] = np.log(lt.std() + 0.1)
        r = minimize(f, w0, jac=True, method="L-BFGS-B")
        self.w = r.x
        return self

    def predict(self, X, te):
        b0, ls, b = self.w[0], self.w[1], self.w[2:]
        return np.exp(b0 + X @ b) * np.log(2) ** np.exp(ls)


# ---------------------------------------------------------------- MLP co kiem duyet (numpy-free: sklearn khong ho tro
# loss tuy bien nen dung torch neu co, xem deep.py)
