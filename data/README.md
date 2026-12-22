# Data layout

The data itself is not in this repository (images, thermal arrays and labels are too large or not public yet).
The scripts expect this layout, relative to the repository root:

```
data/
├── sessions.csv                    # registry of acquisition sessions (fruit, batch, raw folder, start time, status)
├── raw/<fruit>/<session>/          # capture software output, never edited
│   ├── rgb/<date>/*.jpg            # top-down RGB, one capture every 5 min
│   ├── thermal/<date>/*_temp.npy   # radiometric thermal frames (deg C)
│   ├── env/ ...                    # temperature / humidity log
│   ├── manifest.csv, session.json
├── raw/<fruit>/firmness/*.csv      # hand-measured firmness (Shore C), long format
├── interim/<fruit>/<session>/      # per-frame QC, overlays, thermal registration, 5-min environment
├── processed/<fruit>/<session>/    # features.csv (one row per fruit per capture) + crops/<fruit_id>/*.png
├── processed/dataset.csv           # all sessions merged + RUL + folds (scripts/build_dataset.py)
├── labels/eol.csv                  # end-of-life labels (see main README)
└── external/weights/               # optional pretrained weights, not required by the default scripts
```
