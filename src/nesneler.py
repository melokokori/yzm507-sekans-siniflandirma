"""Maskelerden çekirdek tablosu: python -m src.nesneler A|B grup... -> sonuclar/hucre_<yöntem>_<grup>.csv"""
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import pandas as pd

from .oznitelik import cikar
from .segment import temizle
from .temizlik_secimi import maske
from .veri import KOK, kareler, oku

CONFIG = json.loads((KOK / "config.json").read_text(encoding="utf-8"))


def aralik():
    x = [oku(*k) for k in kareler("train")]
    return int(min(a.min() for a in x)), int(max(a.max() for a in x))


def isle(is_):
    y, g, (s, i), lo, hi = is_
    cv2.setNumThreads(1)
    ham = oku(s, i)
    e = temizle(maske(y, s, i), **CONFIG["segmentasyon"][y]["temizlik"])
    r = []
    for c in cikar(ham, e, lo, hi):
        b = list(map(int, c["bbox"].split("-")))
        kenar = b[0] == 0 or b[1] == 0 or b[2] == ham.shape[0] or b[3] == ham.shape[1]
        r.append(dict(method=y, split=g, sequence=s, frame=i, label=int(s == "02"), border=int(kenar), **c))
    return r


def main(y, gruplar):
    lo, hi = aralik()
    with ProcessPoolExecutor(3) as h:
        for g in gruplar:
            d = pd.DataFrame([q for r in h.map(isle, [(y, g, k, lo, hi) for k in kareler(g)], chunksize=4) for q in r])
            d.to_csv(KOK / "sonuclar" / f"hucre_{y}_{g}.csv", index=False, quoting=csv.QUOTE_NONNUMERIC)
            print(y, g, "aralık", (lo, hi), "nesne/kenar/eksik:",
                  d.groupby("sequence").border.agg(["size", "sum"]).to_dict("index"), int(d.isna().sum().sum()))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
