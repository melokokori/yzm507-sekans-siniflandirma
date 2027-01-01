"""GLCM ayar deneyi (yönerge s.5): 16/32 düzey x 1/2 piksel; yalnız geliştirme alt kümesi (seed ile sekans başına 4 kare)."""
import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pandas as pd

from .kontrol import etiket
from .nesneler import aralik
from .oznitelik import DOKU, cikar
from .siniflandir import istatistik
from .veri import KOK, SEED, kareler, oku


def isle(a):
    y, k, L, d, lo, hi = a
    return [dict(method=y, L=L, d=d, sequence=k[0], frame=k[1], label=int(k[0] == "02"), cell_id=c["cell_id"],
                 **{o: c[o] for o in DOKU}) for c in cikar(oku(*k), etiket(y, k), lo, hi, L, d)]


def main():
    rng = np.random.default_rng(SEED)
    ks = [kareler("train", s)[j] for s in ("01", "02") for j in sorted(rng.choice(49, 4, replace=False))]
    lo, hi = aralik()
    with ProcessPoolExecutor(4) as h:
        d = pd.DataFrame([q for r in h.map(isle, [(y, k, L, u, lo, hi) for y in "AB" for k in ks
                                                for L, u in product((16, 32), (1, 2))]) for q in r])
    r = []
    for (y, L, u), q in d.groupby(["method", "L", "d"]):
        t = istatistik(q[DOKU].fillna(q[DOKU].median()), q.label)
        r.append(dict(method=y, L=L, d=u, nesne=len(q), kullanilabilir=int(q.kontrast.notna().sum()),
                      tanimsiz_korelasyon=int(q.korelasyon.isna().sum()),
                      **{f"{o}_{s}": q[q.sequence == s][o].mean() for o in ("kontrast", "homojenlik") for s in ("01", "02")},
                      fisher_kontrast=t.fisher["kontrast"], fisher_homojenlik=t.fisher["homojenlik"]))
    o = pd.DataFrame(r)
    o.to_csv(KOK / "sonuclar" / "glcm_deneyi.csv", index=False, quoting=csv.QUOTE_NONNUMERIC)
    print(ks); print(o.round(3).to_string())


if __name__ == "__main__":
    main()
