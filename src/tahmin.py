"""Adım 05: A ve B için D01-D16 doğrulama+test tahminleri. Test ölçütü HESAPLAMAZ (ilk commit)."""
import csv
import hashlib
import json

import pandas as pd

from .siniflandir import deneyler
from .veri import KOK

Q = dict(index=False, quoting=csv.QUOTE_NONNUMERIC)


def tablo(y, gruplar=("train", "val", "test")):
    return {g: pd.read_csv(KOK / "sonuclar" / f"hucre_{y}_{g}.csv", dtype={"sequence": str}) for g in gruplar}


def main():
    P, C, F, S, B = [], [], [], [], {}
    for y in "AB":
        t = tablo(y)
        C += t.values()
        p, s, f, b = deneyler({g: d[d.border == 0].reset_index(drop=True) for g, d in t.items()})
        P.append(p.assign(method=y))
        S.append(s.assign(method=y))
        F += [d.assign(method=y, split=g) for g, d in f.items()]
        B[y] = b
    p = pd.concat(P, ignore_index=True)
    bas = ["method", "experiment", "unit", "split", "boyut", "sequence", "frame", "cell_id", "label", "pred"]
    p = p[bas + [k for k in p.columns if k not in bas]]
    p.to_csv(KOK / "predictions.csv", **Q)
    pd.concat(C).to_csv(KOK / "cells.csv", **Q)
    f = pd.concat(F)
    f[["method", "split"] + [k for k in f.columns if k not in ("method", "split")]].to_csv(KOK / "frames.csv", **Q)
    s = pd.concat(S)
    s[["method", "duzey"] + [k for k in s.columns if k not in ("method", "duzey")]].to_csv(KOK / "selection.csv", **Q)
    (KOK / "sonuclar" / "secim_bilgisi.json").write_text(json.dumps(B, ensure_ascii=False, indent=2), encoding="utf-8")
    print(p.groupby(["method", "split", "unit"]).experiment.nunique().to_string())
    print("karar yok:", int(p.pred.isna().sum()), "| sha256", hashlib.sha256((KOK / "predictions.csv").read_bytes()).hexdigest()[:16])


if __name__ == "__main__":
    main()
