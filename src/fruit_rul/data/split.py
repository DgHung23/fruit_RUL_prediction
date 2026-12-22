"""Chia train/val/test theo DON VI QUA (va theo dot) de tranh ro ri du lieu.

Cac frame cua cung mot qua rat giong nhau; neu chia ngau nhien theo frame, mo hinh "nho mat" qua
va diem so ao. Quy tac: mot qua chi nam trong mot tap. Khi co nhieu dot/loai qua, dung
leave-one-session-out de do kha nang tong quat sang dot moi.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold


def fruit_uid(df: pd.DataFrame) -> pd.Series:
    return df["session_id"].astype(str) + "/" + df["fruit_id"].astype(str)


def group_kfold(df: pd.DataFrame, n_splits=3, seed=42):
    g = fruit_uid(df)
    uniq = g.unique()
    rng = np.random.default_rng(seed)
    perm = {u: i for i, u in enumerate(rng.permutation(uniq))}
    gk = GroupKFold(n_splits=min(n_splits, len(uniq)))
    for tr, va in gk.split(df, groups=g.map(perm)):
        yield tr, va


def leave_session_out(df: pd.DataFrame):
    for s in df["session_id"].unique():
        va = np.where(df["session_id"] == s)[0]
        tr = np.where(df["session_id"] != s)[0]
        yield tr, va


def assert_no_leak(df: pd.DataFrame, tr, va):
    g = fruit_uid(df)
    inter = set(g.iloc[tr]) & set(g.iloc[va])
    assert not inter, f"Ro ri: qua xuat hien o ca train va val: {sorted(inter)[:5]}"


def standardize_by_fold(df: pd.DataFrame, cols, train_idx) -> pd.DataFrame:
    """Chuan hoa z-score bang trung binh/do lech chuan CHI cua tap train trong fold (tranh ro ri do
    tien xu ly tren toan bo du lieu, Kapoor & Narayanan 2023). Tra ve ban sao; ap dung lai cho moi fold."""
    out = df.copy()
    tr = df.iloc[train_idx][list(cols)]
    mu, sd = tr.mean(), tr.std(ddof=0).replace(0, 1.0)
    out[list(cols)] = (df[list(cols)] - mu) / sd
    return out
