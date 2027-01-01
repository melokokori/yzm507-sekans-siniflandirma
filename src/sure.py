"""ms/kare = maske üretimi + temizlik/ayırma (dosya okuma hariç) -> segmentation.csv'ye ms sütunu."""
import csv
import time

import pandas as pd

from .nesneler import CONFIG
from .segment import klasik_maske, temizle
from .temizlik_secimi import maske
from .veri import KOK, oku


def main():
    d = pd.read_csv(KOK / "segmentation.csv", dtype={"sequence": str}).drop(columns=["maske_ms", "temizlik_ms", "ms"], errors="ignore")
    u = pd.read_csv(KOK / "sonuclar" / "sure_unet.csv", dtype={"sequence": str}).set_index(["sequence", "frame"]).maske_ms
    klasik_maske(oku("01", 22))
    a, b = [], []
    for _, q in d.iterrows():
        x = oku(q.sequence, q.frame)
        t = time.perf_counter(); m = klasik_maske(x); s = (time.perf_counter() - t) * 1000
        if q.method == "B":
            m, s = maske("B", q.sequence, q.frame), u[q.sequence, q.frame]
        t = time.perf_counter(); temizle(m, **CONFIG["segmentasyon"][q.method]["temizlik"])
        a.append(round(s, 2)); b.append(round((time.perf_counter() - t) * 1000, 2))
    d["maske_ms"], d["temizlik_ms"] = a, b
    d["ms"] = d.maske_ms + d.temizlik_ms
    d.to_csv(KOK / "segmentation.csv", index=False, quoting=csv.QUOTE_NONNUMERIC)
    print(d.groupby(["split", "method", "sequence"])[["maske_ms", "temizlik_ms", "ms"]].mean().round(1).to_string())


if __name__ == "__main__":
    main()
