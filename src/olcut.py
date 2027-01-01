"""Adım 06: kilitli predictions.csv -> metrics.csv ve karışıklık matrisleri."""
import csv

import numpy as np
import pandas as pd

from .veri import KOK


def olc(d):
    y, p = d.label.to_numpy(), d.pred.to_numpy(float)
    c = {f"g{a}t{b}": int(((y == a) & (p == b)).sum()) for a in (0, 1) for b in (0, 1)}
    ky = [int((np.isnan(p) & (y == a)).sum()) for a in (0, 1)]
    n0, n1 = int((y == 0).sum()), int((y == 1).sum())
    tp, fp, tn = c["g1t1"], c["g0t1"], c["g0t0"]
    du = tp / n1 if n1 else np.nan
    oz = tn / n0 if n0 else np.nan
    ke = tp / (tp + fp) if tp + fp else np.nan
    return dict(n0=n0, n1=n1, dogruluk=(tp + tn) / len(d), dengeli_dogruluk=(du + oz) / 2, kesinlik=ke, duyarlilik=du,
                f1=2 * tp / (tp + fp + n1) if tp + fp + n1 else np.nan, **c, karar_yok0=ky[0], karar_yok1=ky[1],
                karar_orani=float(np.mean(~np.isnan(p))))


def main():
    p = pd.read_csv(KOK / "predictions.csv", dtype={"sequence": str})
    r = [dict(zip(["method", "experiment", "split", "unit", "boyut"], k)) | olc(d)
         for k, d in p.groupby(["method", "experiment", "split", "unit", "boyut"])]
    m = pd.DataFrame(r)
    assert len(m) == 64 and m[["f1", "dogruluk", "dengeli_dogruluk"]].max().max() <= 1
    m.to_csv(KOK / "metrics.csv", index=False, quoting=csv.QUOTE_NONNUMERIC)
    for o in ("dengeli_dogruluk", "f1"):
        print(o); print(m.pivot(index=["experiment", "unit"], columns=["split", "method"], values=o).round(3).to_string())


if __name__ == "__main__":
    main()
