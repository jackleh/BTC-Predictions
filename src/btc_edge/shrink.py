"""Deviation shrinkage: right-size the model's disagreement with the market.

Fit on OUT-OF-FOLD (p_hat, mid, y) triples only -- in-sample deviations look
artificially accurate and understate the shrinkage needed at serve time
(spec 2026-07-14 deviation-shrinkage design §1). The map is isotonic
(monotone), anchored so map(0) = 0 exactly, and extrapolates flat.
"""
import datetime as dt
import json
import os
import numpy as np
from sklearn.isotonic import IsotonicRegression

def fit_deviation_map(d, resid, n_oof: int, pin_ts: int) -> dict:
    d = np.asarray(d, float)
    resid = np.asarray(resid, float)
    iso = IsotonicRegression(out_of_bounds="clip").fit(d, resid)
    x = [float(v) for v in iso.X_thresholds_]
    y = [float(v) for v in iso.y_thresholds_]
    # anchor: subtract the fitted value at d=0 so a zero deviation never
    # moves a prediction away from mid. Exact under linear interpolation
    # (uniform offset of y values shifts interp() by the same constant).
    offset = float(np.interp(0.0, x, y))
    y = [v - offset for v in y]
    return {"x": x, "y": y, "n_oof": int(n_oof), "pin_ts": int(pin_ts),
            "fitted_at": dt.datetime.now(dt.UTC).isoformat()}

def apply_map(art: dict, p_hat: float, mid: float) -> float:
    dev = np.interp(p_hat - mid, art["x"], art["y"])  # flat outside range
    # Optional deviation scale ("shrink strength"): artifacts without the key
    # (all pre-2026-07-16 fits) behave exactly as before (scale=1).
    dev *= art.get("scale", 1.0)
    return float(np.clip(mid + dev, 0.01, 0.99))

def save_map(art: dict, models_dir: str) -> None:
    with open(os.path.join(models_dir, "shrink.json"), "w") as f:
        json.dump(art, f)

def load_map(models_dir: str) -> dict | None:
    path = os.path.join(models_dir, "shrink.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)
