"""Hata galerisi verisi: TRA işaretleri ile nesne eşleşmesi -> kaçırılan, birleşmiş, parçalanmış, fazladan (val+test).

İşaret bir nesnenin altındaysa ona aittir. Nesnede >=2 işaret: birleşmiş. Bir ST çekirdeği alanının >=%20'sini
>=2 nesne paylaşıyorsa: parçalanmış. İşaretsiz ve parçalanmaya ait olmayan nesne: fazladan. Nesnesiz işaret: kaçırılan."""
import csv
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from skimage import measure

from .kontrol import etiket
from .veri import KOK, kareler, oku


def isle(a):
    y, g, k = a
    e, t, st = etiket(y, k), oku(*k, "TRA").astype(np.int64), oku(*k, "ST").astype(np.int64)
    r, sahip = [], {}
    o = dict(method=y, split=g, sequence=k[0], frame=k[1])
    for p in measure.regionprops(t):
        v, n = np.unique(e[t == p.label], return_counts=True)
        n = n[v > 0]; v = v[v > 0]
        if len(v):
            sahip.setdefault(int(v[n.argmax()]), []).append(p.label)
        else:
            r.append(dict(**o, tur="kacirilan", cell_id=-1, cy=p.centroid[0], cx=p.centroid[1]))
    parca = set()
    for p in measure.regionprops(st):
        v, n = np.unique(e[st == p.label], return_counts=True)
        v = [int(a) for a, b in zip(v, n) if a and b >= 0.2 * p.area]
        if len(v) > 1:
            parca |= set(v)
            r.append(dict(**o, tur="parcalanmis", cell_id=v[0], cy=p.centroid[0], cx=p.centroid[1]))
    for p in measure.regionprops(e):
        n = len(sahip.get(p.label, []))
        if n > 1:
            r.append(dict(**o, tur="birlesmis", cell_id=p.label, cy=p.centroid[0], cx=p.centroid[1]))
        if n == 0 and p.label not in parca:
            r.append(dict(**o, tur="fazladan", cell_id=p.label, cy=p.centroid[0], cx=p.centroid[1]))
    return r


def main():
    with ProcessPoolExecutor(5) as h:
        d = pd.DataFrame([q for r in h.map(isle, [(y, g, k) for y in "AB" for g in ("val", "test") for k in kareler(g)],
                                           chunksize=4) for q in r])
    d.to_csv(KOK / "sonuclar" / "hata_turleri.csv", index=False, quoting=csv.QUOTE_NONNUMERIC)
    print(d.groupby(["split", "method", "sequence", "tur"]).size().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
