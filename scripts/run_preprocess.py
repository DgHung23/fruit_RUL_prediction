"""Chay pipeline tien xu ly cho 1 phien.

Vi du:
  python scripts/run_preprocess.py --session 20261208_181219_MANGO_01
  python scripts/run_preprocess.py --session 20261208_181219_MANGO_01 --max-frames 50 --no-crops
"""
import argparse, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fruit_rul.config import load_config
from fruit_rul.pipeline import process_session

ap = argparse.ArgumentParser()
ap.add_argument("--session", required=True)
ap.add_argument("--max-frames", type=int)
ap.add_argument("--no-crops", action="store_true")
ap.add_argument("--no-overlays", action="store_true")
ap.add_argument("--workers", type=int, default=1, help="so process song song (vd 4); mac dinh 1")
a = ap.parse_args()
cfg = load_config(ROOT, a.session)
fruit = cfg["fruit"]
raw = ROOT / cfg["paths"]["raw"] / fruit / a.session
df = process_session(raw, cfg, ROOT / cfg["paths"]["interim"] / fruit / a.session,
                     ROOT / cfg["paths"]["processed"] / fruit / a.session,
                     save_crops=not a.no_crops, save_overlays=not a.no_overlays, max_frames=a.max_frames, workers=a.workers)
print(f"Xong: {len(df)} dong (qua x thoi diem), {df['fruit_id'].nunique()} qua")
