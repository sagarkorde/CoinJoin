"""
E21 - Table 13 under the deterministic split, and what carries the WabiSabi result.

Part 1. E20 made the Table 12 split deterministic, but Table 13 still came from
E16, whose split was not. This recomputes the Table 13 bootstrap with E20's
row construction, so both tables describe the same models on the same split.

Part 2. Withholding transaction version as well as the size family shows how
much of the WabiSabi result (Table 18, size withheld) rests on that one field.

Place in research/experiments/ beside exp16 and exp20.
Outputs: results/e21_table13.csv, e21_table13_paired.csv, e21_wabisabi_ablation.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import matthews_corrcoef
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))

import exp20_table12_determinism as e20                      # noqa: E402
from config import RESULTS                                   # noqa: E402
from exp16_detection_uncertainty import bootstrap_ci, paired_ci  # noqa: E402
from metrics import select_threshold                         # noqa: E402

POOLS = np.array([0.001, 0.01, 0.05, 0.5])


def prepare(data, cols):
    data, tr, va, te = e20.split(data, True)
    X = np.nan_to_num(data[cols].to_numpy(dtype=np.float32),
                      nan=0.0, posinf=0.0, neginf=0.0)
    X = StandardScaler().fit(X[tr]).transform(X).astype(np.float32)
    return data, X, data["y"].to_numpy().astype(int), tr, va, te


def predict(name, seed, X, y, tr, va, te):
    clf = e20.build_model(name, seed)
    clf.fit(X[tr], y[tr])
    thr = select_threshold(y[va], clf.predict_proba(X[va])[:, 1], criterion="f1")
    return (clf.predict_proba(X[te])[:, 1] >= thr).astype(int)


def table13(g):
    data, X, y, tr, va, te = prepare(g, e20.STRICT_COLS)
    avg = data["avg_output_value"].to_numpy(dtype=np.float64)[te]
    rule = (np.min(np.abs(avg[:, None] - POOLS) / POOLS, axis=1) <= 1e-7).astype(int)
    rows = [dict(bootstrap_ci(y[te], rule, seed=0), model="RuleBaseline", seed=-1)]
    pairs = []
    for name in ("HistGradientBoosting", "RandomForest"):
        for seed in e20.SEEDS:
            p = predict(name, seed, X, y, tr, va, te)
            rows.append(dict(bootstrap_ci(y[te], p, seed=seed), model=name, seed=seed))
            if seed == e20.SEEDS[0]:
                for m in ("mcc", "f1"):
                    pairs.append(dict(paired_ci(y[te], p, rule, metric=m, seed=0),
                                      model=name, seed=seed))
    return pd.DataFrame(rows), pd.DataFrame(pairs)


def ablation(g):
    base = [c for c in e20.STRICT_COLS if c not in e20.SIZE_FAMILY]
    regimes = {"size withheld": base,
               "size and version withheld": [c for c in base if c != "version"],
               "version only": ["version"]}
    rows = []
    for r, cols in regimes.items():
        _, X, y, tr, va, te = prepare(g, cols)
        for name in e20.MODELS:
            for seed in e20.SEEDS:
                rows.append({"regime": r, "n_features": len(cols), "model": name,
                             "seed": seed, "mcc": matthews_corrcoef(
                                 y[te], predict(name, seed, X, y, tr, va, te))})
    return pd.DataFrame(rows)


def main() -> None:
    cand, feats = e20.load()
    t, p = table13(e20.group_frame(cand, feats, "whirlpool_candidate", True))
    a = ablation(e20.group_frame(cand, feats, "wasabi2_candidate", True))
    t.to_csv(RESULTS / "e21_table13.csv", index=False)
    p.to_csv(RESULTS / "e21_table13_paired.csv", index=False)
    a.to_csv(RESULTS / "e21_wabisabi_ablation.csv", index=False)
    print(t.groupby("model")[["mcc", "mcc_lo", "mcc_hi", "f1"]].mean().round(4))
    print(p.to_string(index=False))
    print(a.groupby(["regime", "model"]).mcc.mean().unstack().round(4))


if __name__ == "__main__":
    main()
