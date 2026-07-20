import datetime as dt
import json
import os
import joblib
import numpy as np
import xgboost as xgb
from sklearn.isotonic import IsotonicRegression
from . import features as F
from . import shrink as shrink_mod
from .dataset import walk_forward_splits

_PARAMS = dict(n_estimators=300, max_depth=5, learning_rate=0.05,
               subsample=0.8, colsample_bytree=0.8, n_jobs=4,
               objective="binary:logistic", eval_metric="logloss")

def brier(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.mean((p - y) ** 2))

def calibration_table(y, p, bins=10):
    y, p = np.asarray(y, float), np.asarray(p, float)
    edges = np.linspace(0, 1, bins + 1)
    out = []
    for lo, hi in zip(edges, edges[1:]):
        m = (p >= lo) & (p < hi) if hi < 1 else (p >= lo) & (p <= hi)
        out.append({"lo": round(float(lo), 2), "hi": round(float(hi), 2),
                    "n": int(m.sum()),
                    "p_mean": float(p[m].mean()) if m.any() else None,
                    "y_rate": float(y[m].mean()) if m.any() else None})
    return out

def train(X, y, ts, out_dir: str, feature_names=None, train_days=540, val_days=30,
          oof_out: dict | None = None, params: dict | None = None) -> str:
    os.makedirs(out_dir, exist_ok=True)
    xgb_params = _PARAMS | (params or {})
    feature_names = feature_names if feature_names is not None else F.FEATURE_NAMES
    fallback = [(np.arange(int(len(X) * 0.8)), np.arange(int(len(X) * 0.8), len(X)))]
    splits = (walk_forward_splits(ts, train_days=train_days, val_days=val_days)
              if train_days > 0 and val_days > 0 else []) or fallback
    oof_idx, oof_raw = [], []
    for tr, va in splits[:-1]:
        clf = xgb.XGBClassifier(**xgb_params).fit(X[tr], y[tr])
        p = clf.predict_proba(X[va])[:, 1]
        if oof_out is not None:
            oof_idx.append(va)
            oof_raw.append(p)
        print(f"fold val_end={dt.datetime.fromtimestamp(int(ts[va].max()), dt.UTC):%Y-%m}"
              f" brier={brier(y[va], p):.5f} base={brier(y[va], np.full(len(va), y[tr].mean())):.5f}")
    tr, va = splits[-1]
    clf = xgb.XGBClassifier(**xgb_params).fit(X[tr], y[tr])
    p_va = clf.predict_proba(X[va])[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.01, y_max=0.99).fit(p_va, y[va])
    if oof_out is not None:
        idx = np.concatenate(oof_idx) if oof_idx else np.array([], dtype=int)
        raw = np.concatenate(oof_raw) if oof_raw else np.array([])
        oof_out["idx"] = idx
        oof_out["p_cal"] = (np.clip(iso.predict(raw), 0.01, 0.99)
                            if len(raw) else raw)
        oof_out["final_va_idx"] = np.asarray(va)
    version = "v" + dt.datetime.now(dt.UTC).strftime("%Y%m%d%H%M")
    clf.save_model(os.path.join(out_dir, "model.json"))
    joblib.dump(iso, os.path.join(out_dir, "calib.joblib"))
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump({"feature_names": feature_names,
                   "train_end_ts": int(ts[va].max()), "version": version}, f)
    return version

class Model:
    def __init__(self, clf, iso, meta, shrink_art=None):
        self._clf, self._iso = clf, iso
        self.version = meta["version"]
        self.train_end_ts = meta["train_end_ts"]
        self._names = meta["feature_names"]
        self._shrink = shrink_art

    @property
    def feature_names(self) -> list:
        return list(self._names)

    def predict_p_up(self, feats: dict) -> float:
        x = np.array([[feats[k] for k in self._names]])
        raw = float(self._clf.predict_proba(x)[0, 1])
        p = float(np.clip(self._iso.predict([raw])[0], 0.01, 0.99))
        if self._shrink is not None:
            p = shrink_mod.apply_map(self._shrink, p, feats["market_mid"])
        return p

def load(models_dir: str, apply_shrink: bool = True) -> Model:
    """apply_shrink=False loads the raw calibrated model with no deviation
    shrinkage even when shrink.json is present -- the sweep harness needs
    raw predictions so it can apply differently-scaled shrink maps itself."""
    clf = xgb.XGBClassifier()
    clf.load_model(os.path.join(models_dir, "model.json"))
    iso = joblib.load(os.path.join(models_dir, "calib.joblib"))
    with open(os.path.join(models_dir, "meta.json")) as f:
        meta = json.load(f)
    return Model(clf, iso, meta,
                 shrink_mod.load_map(models_dir) if apply_shrink else None)
