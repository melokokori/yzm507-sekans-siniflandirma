"""Adım 01: envanter, split.csv, TRA iz kesişimleri, vize kareleriyle örtüşme."""
import csv
from itertools import combinations

import numpy as np
import pandas as pd

from .veri import KARE_SAYISI, KOK, SEKANSLAR, grup, oku, yollar

# Vizede kullanılan kareler (vize deposu selected_frames.csv)
VIZE = {
    "01": {"gelistirme": [0, 2, 4, 7, 14, 31, 35, 41, 44, 73], "dogrulama": [22, 52, 56, 62, 82]},
    "02": {"test": [*range(12, 17), *range(26, 31), *range(63, 68)]},
}


def main():
    (KOK / "sonuclar").mkdir(exist_ok=True)
    satir, izler = [], {}
    for s in SEKANSLAR:
        for i in range(KARE_SAYISI):
            y = yollar(s, i)
            x = oku(s, i)
            tra = oku(s, i, "TRA")
            assert x.shape == tra.shape == oku(s, i, "ST").shape
            kimlik = set(np.unique(tra).tolist()) - {0}
            g = grup(i)
            izler.setdefault((s, g), set()).update(kimlik)
            vize = next((r for r, k in VIZE[s].items() if i in k), "")
            satir.append(dict(sequence=s, frame=i, split=g, height=x.shape[0], width=x.shape[1],
                              dtype=str(x.dtype), min=int(x.min()), max=int(x.max()),
                              gt_seg=int(y["GT"].exists()), st_seg=int(y["ST"].exists()),
                              gt_tra=int(y["TRA"].exists()), tra_count=len(kimlik), vize_rolu=vize))
    d = pd.DataFrame(satir)
    d.to_csv(KOK / "split.csv", index=False, quoting=csv.QUOTE_NONNUMERIC)
    print(d.groupby(["sequence", "split"]).agg(kare=("frame", "size"), gt_seg=("gt_seg", "sum"),
                                               st=("st_seg", "sum"), vize=("vize_rolu", lambda v: (v != "").sum())))
    kes = []
    for s in SEKANSLAR:
        for a, b in combinations(["test", "val", "train"], 2):
            A, B = izler[s, a], izler[s, b]
            kes.append(dict(sequence=s, grup_a=a, grup_b=b, iz_a=len(A), iz_b=len(B), ortak=len(A & B),
                            ortak_a_orani=round(len(A & B) / len(A), 4)))
    k = pd.DataFrame(kes)
    k.to_csv(KOK / "sonuclar" / "iz_kesisimi.csv", index=False, quoting=csv.QUOTE_NONNUMERIC)
    print(k)


if __name__ == "__main__":
    main()
