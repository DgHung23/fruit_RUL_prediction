"""Gan ID qua theo vi tri tren luoi va phat hien su kien cam/di chuyen qua.

Vi qua bi lay ra (do do cung, xoay mat) roi dat lai, vi tri pixel thay doi giua cac ngay.
Vi vay ID duoc gan lai moi frame bang thu tu hang/cot, khong dung vi tri co dinh.
"""
from __future__ import annotations
import numpy as np


def assign_grid_ids(objs: list[dict], layout: dict) -> list[dict]:
    rows, cols = int(layout["rows"]), int(layout["cols"])
    ids = layout["ids"]
    if len(objs) != rows * cols:
        for o in objs:
            o["fruit_id"] = None
        return objs
    ys = np.array([o["centroid"][1] for o in objs])
    order = np.argsort(ys)
    for r in range(rows):
        row_objs = [objs[i] for i in order[r * cols:(r + 1) * cols]]
        row_objs.sort(key=lambda o: o["centroid"][0])
        for c, o in enumerate(row_objs):
            o["fruit_id"] = ids[r][c]
            o["grid_rc"] = (r, c)
    return objs


def handling_events(df, shift_px: float, id_col="fruit_id", x="cx", y="cy", t="index"):
    """df: 1 dong / qua / frame. Danh dau frame co qua dich tam > shift_px so voi frame truoc.
    Tra ve df them cot 'shift_px', 'handled' (bool) va 'segment_id' (doan lien tuc giua 2 lan cam)."""
    df = df.sort_values([id_col, t]).copy()
    d = df.groupby(id_col)[[x, y]].diff()
    df["shift_px"] = np.hypot(d[x], d[y])
    frame_handled = df.groupby(t)["shift_px"].max().fillna(0) > shift_px
    df["handled"] = df[t].map(frame_handled)
    seg = frame_handled.sort_index().cumsum()
    df["segment_id"] = df[t].map(seg).astype(int)
    return df.sort_values([t, id_col]).reset_index(drop=True)
