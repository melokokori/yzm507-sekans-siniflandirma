"""Kontrol incelemeleri (yönerge s.9): python -m src.kontrol onisleme|sinir|gorsel"""
import csv
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd

from .nesneler import CONFIG, aralik
from .olcut import olc
from .oznitelik import cikar
from .segment import temizle
from .siniflandir import TUM, Hazirlik, Merkez
from .temizlik_secimi import maske
from .veri import KOK, grup, kareler, oku, yollar

Q = dict(index=False, quoting=csv.QUOTE_NONNUMERIC)
OLCU = ["alan", "cevre", "dairesellik", "ortalama", "kontrast", "entropi"]


def etiket(y, k):
    return temizle(maske(y, *k), **CONFIG["segmentasyon"][y]["temizlik"])


def surumler(ham):
    a, b = float(ham.min()), float(ham.max())
    mm = np.zeros(ham.shape) if a == b else (ham.astype(float) - a) / (b - a)
    c = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(np.rint(mm * 255).astype(np.uint8)) / 255.0
    return {"minmaks": mm, "clahe": c}


def _on(a):
    y, g, k = a
    cv2.setNumThreads(1)
    e, ham = etiket(y, k), oku(*k)
    return [dict(method=y, split=g, surum=v, sequence=k[0], frame=k[1], label=int(k[0] == "02"), **c)
            for v, x in surumler(ham).items() for c in cikar(x, e, 0.0, 1.0)]


def onisleme():
    with ProcessPoolExecutor(5) as h:
        d = pd.DataFrame([q for r in h.map(_on, [(y, g, k) for y in "AB" for g in ("train", "val", "test")
                                                for k in kareler(g)], chunksize=4) for q in r])
    ham = pd.read_csv(KOK / "cells.csv", dtype={"sequence": str})
    ic = ham[ham.border == 0][["method", "sequence", "frame", "cell_id"]]
    d = d.merge(ic, on=list(ic.columns))  # aynı nesneler, kenar kuralı aynı
    d = pd.concat([ham[ham.border == 0].assign(surum="ham"), d], ignore_index=True)
    r = []
    for (y, v), q in d.groupby(["method", "surum"], sort=False):
        t = q[q.split == "train"]
        hz = Hazirlik(t, TUM)
        m = Merkez(hz(t), t.label)
        for g in ("val", "test"):
            z = q[q.split == g]
            r.append(dict(method=y, surum=v, split=g, boyut=len(hz.gecerli), **olc(z.assign(pred=m(hz(z))[0]))))
    o = pd.DataFrame(r)
    o.to_csv(KOK / "sonuclar" / "kontrol_onisleme.csv", **Q)
    k = pd.read_csv(KOK / "metrics.csv").query("experiment=='D07'").set_index(["method", "split"]).dengeli_dogruluk
    for _, s in o[o.surum == "ham"].iterrows():
        assert np.isclose(s.dengeli_dogruluk, k[s.method, s.split])  # ham sürüm = kilitli D07
    print(o[["method", "surum", "split", "n0", "n1", "boyut", "dengeli_dogruluk", "f1"]].round(3).to_string())


def eslestir(e, gt):
    """IoU >= 0,50, en yüksekten başlayarak bire bir: {gt kimliği: (nesne kimliği, IoU)}"""
    c = []
    for j in np.unique(gt[gt > 0]):
        m = gt == j
        for i, n in zip(*np.unique(e[m], return_counts=True)):
            if i:
                u = n / (m.sum() + (e == i).sum() - n)
                if u >= 0.5:
                    c.append((u, int(j), int(i)))
    r, kul = {}, set()
    for u, j, i in sorted(c, reverse=True):
        if j not in r and i not in kul:
            r[j] = (i, u); kul.add(i)
    return r


def _sinir(a):
    k, lo, hi = a
    cv2.setNumThreads(1)
    ham, gt = oku(*k), oku(*k, "GT").astype(np.int64)
    G = {c["cell_id"]: c for c in cikar(ham, gt, lo, hi)}
    es, O = {}, {}
    for y in "AB":
        e = etiket(y, k)
        es[y] = eslestir(e, gt)
        O[y] = {c["cell_id"]: c for c in cikar(ham, e, lo, hi)}
    r = []
    for j, g in G.items():
        s = dict(split=grup(k[1]), sequence=k[0], frame=k[1], gt_id=j)
        for y in "AB":
            i, u = es[y].get(j, (np.nan, np.nan))
            s[f"{y}_cell"], s[f"{y}_iou"] = i, u
            for o in OLCU:
                s[f"{y}_{o}_fark"] = abs(O[y][i][o] - g[o]) if i == i else np.nan
        s |= {f"gt_{o}": g[o] for o in OLCU}
        r.append(s)
    return r


def sinir():
    lo, hi = aralik()
    ks = [k for g in ("train", "val", "test") for k in kareler(g) if yollar(*k)["GT"].exists()]
    with ProcessPoolExecutor(5) as h:
        d = pd.DataFrame([q for r in h.map(_sinir, [(k, lo, hi) for k in ks]) for q in r])
    d.to_csv(KOK / "sonuclar" / "kontrol_sinir.csv", **Q)
    d["A_var"], d["B_var"] = d.A_cell.notna(), d.B_cell.notna()
    d["ikisi"] = d.A_var & d.B_var
    print(d.groupby(["split", "sequence"]).agg(kare=("frame", "nunique"), gt=("gt_id", "size"), A=("A_var", "sum"),
          B=("B_var", "sum"), ikisi=("ikisi", "sum"), A_iou=("A_iou", "mean"), B_iou=("B_iou", "mean")).round(3).to_string())
    o = d[d.ikisi]
    print(pd.DataFrame({y: {k: o[f"{y}_{k}_fark"].mean() for k in OLCU} for y in "AB"}).assign(
        gt_ort=[o["gt_" + k].mean() for k in OLCU], A_daha_yakin=[(o[f"A_{k}_fark"] < o[f"B_{k}_fark"]).mean() for k in OLCU]).round(3).to_string())


def gorsel():
    g = pd.read_csv(KOK / "sonuclar" / "gorsel_tahmin.csv", dtype={"sequence": str, "tahmin": str})
    p = pd.read_csv(KOK / "predictions.csv", dtype={"sequence": str})
    for y in "AB":
        for e in ("D12", "D16"):
            q = p[(p.method == y) & (p.experiment == e) & (p.split == "val")][["sequence", "frame", "pred", "n0", "n1"]]
            g = g.merge(q.rename(columns={"pred": f"{y}_{e}", "n0": f"{y}_{e}_n0", "n1": f"{y}_{e}_n1"}), on=["sequence", "frame"])
    g.to_csv(KOK / "sonuclar" / "kontrol_gorsel.csv", **Q)
    print(g.to_string())


if __name__ == "__main__":
    globals()[sys.argv[1]]()
