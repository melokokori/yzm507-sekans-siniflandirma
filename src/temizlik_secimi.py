"""Maske temizliği seçimi: 32 doğrulama karesi, ST Dice + TRA sayım hatası. Test karesi okunmaz."""
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import product

import cv2
import numpy as np
import pandas as pd

from .segment import klasik_maske, temizle
from .veri import KOK, SEED, kareler, oku

ADAYLAR = [dict(ac=0, kapa=0, doldur=False, min_alan=300, ayir=0)] + [
    dict(ac=a, kapa=k, doldur=True, min_alan=m, ayir=w)
    for a, k, m, w in product((0, 2, 4), (0, 2), (300, 500), (0, 12, 18))]


def maske(y, s, i):
    if y == "A":
        return klasik_maske(oku(s, i))
    yol = KOK / "final" / str(SEED) / "binary" / s / f"t{i:03d}.png"
    return cv2.imdecode(np.fromfile(yol, np.uint8), 0) > 0


def isle(y, k):
    m, st = maske(y, *k), oku(*k, "ST") > 0
    n = len(np.unique(oku(*k, "TRA"))) - 1
    r = []
    for j, a in enumerate(ADAYLAR):
        e = temizle(m, **a)
        p = e > 0
        r.append(dict(aday=j, sequence=k[0], dice=2 * (p & st).sum() / (p.sum() + st.sum()), hata=int(e.max()) - n))
    return r


def main(y):
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(4) as h:
        d = pd.DataFrame([q for r in h.map(lambda k: isle(y, k), kareler("val")) for q in r])
    o = d.groupby("aday").agg(dice=("dice", "mean"), mae=("hata", lambda v: v.abs().mean()), bias=("hata", "mean"))
    for s in ("01", "02"):
        q = d[d.sequence == s].groupby("aday")
        o["dice_" + s], o["mae_" + s] = q.dice.mean(), q.hata.apply(lambda v: v.abs().mean())
    o = pd.DataFrame(ADAYLAR).join(o).sort_values(["mae", "dice"], ascending=[True, False])
    o.to_csv(KOK / "sonuclar" / f"temizlik_{y}.csv", index_label="aday")
    print(y, "\n", o.head(8).round(3).to_string(), "\nVize ayarı:\n", o.loc[[0]].round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1])
