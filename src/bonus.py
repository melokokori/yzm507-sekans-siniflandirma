"""Bonus B2, B3, B4 (yönerge s.10): python -m src.bonus b2|b3|b4. Kilitli tahminler değişmez."""
import csv
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd

from .kontrol import etiket
from .nesneler import aralik
from .olcut import olc
from .oznitelik import YOGUNLUK, yogunluk
from .siniflandir import Hazirlik, Merkez
from .veri import KOK, kareler, oku

Q = dict(index=False, quoting=csv.QUOTE_NONNUMERIC)
SON = KOK / "sonuclar"


def d07(g="test"):
    p = pd.read_csv(KOK / "predictions.csv", dtype={"sequence": str})
    return p[(p.experiment == "D07") & (p.split == g)][["method", "sequence", "frame", "cell_id", "label", "pred"]]


def b2():
    s = pd.read_csv(SON / "kontrol_sinir.csv", dtype={"sequence": str})
    s = s[(s.split == "test") & s.A_cell.notna() & s.B_cell.notna()]
    p = d07()
    for y in "AB":
        s = s.merge(p[p.method == y].rename(columns={"cell_id": f"{y}_cell", "pred": f"{y}_pred"}).drop(columns="method"),
                    on=["sequence", "frame", f"{y}_cell"], how="left", suffixes=("", "_2"))
    kenar = int((s.A_pred.isna() | s.B_pred.isna()).sum())
    s = s.dropna(subset=["A_pred", "B_pred"])
    a, b = s.A_pred == s.label, s.B_pred == s.label
    r = [dict(kume=k, method=y, **olc(q)) for y in "AB" for k, q in
         (("tum", p[p.method == y]), ("ortak", s.assign(pred=s[f"{y}_pred"])))]
    pd.DataFrame(r).to_csv(SON / "bonus_b2.csv", **Q)
    u = dict(ortak=len(s), kenar_nedeniyle_tahminsiz=kenar, ikisi_dogru=int((a & b).sum()), yalniz_A=int((a & ~b).sum()),
             yalniz_B=int((~a & b).sum()), ikisi_yanlis=int((~a & ~b).sum()))
    pd.DataFrame([u]).to_csv(SON / "bonus_b2_uyum.csv", **Q)
    print("B2", u); print(pd.DataFrame(r)[["kume", "method", "n0", "n1", "dengeli_dogruluk", "f1"]].round(3).to_string())


def _b3(a):
    g, k, lo, hi = a
    x = oku(*k).astype(float)
    m = ((etiket("A", k) > 0) | (etiket("B", k) > 0)).astype(np.uint8)
    yy, xx = np.mgrid[-3:4, -3:4]
    arka = cv2.dilate(m, (yy**2 + xx**2 <= 9).astype(np.uint8)) == 0
    return dict(split=g, sequence=k[0], frame=k[1], label=int(k[0] == "02"), kare_ort=x.mean(),
                **dict(zip(["ap_" + o for o in YOGUNLUK], yogunluk(x[arka], lo, hi))))


def b3():
    lo, hi = aralik()
    with ProcessPoolExecutor(3) as h:
        d = pd.DataFrame(h.map(_b3, [(g, k, lo, hi) for g in ("train", "val", "test") for k in kareler(g)], chunksize=4))
    f = pd.read_csv(KOK / "frames.csv", dtype={"sequence": str})
    for y in "AB":
        d = d.merge(f[f.method == y][["sequence", "frame", "ortalama_ort"]].rename(columns={"ortalama_ort": f"hucre_{y}"}),
                    on=["sequence", "frame"], how="left")
    d.to_csv(SON / "bonus_b3_girdiler.csv", **Q)
    G = {"kare ortalaması": ["kare_ort"], "arka plan 8": ["ap_" + o for o in YOGUNLUK],
         "çekirdek ort. A": ["hucre_A"], "çekirdek ort. B": ["hucre_B"]}
    t, r = d[d.split == "train"], []
    for ad, s in G.items():
        hz = Hazirlik(t, s)
        m = Merkez(hz(t), t.label)
        r += [dict(girdi=ad, split=g, boyut=len(hz.gecerli), **olc(z.assign(pred=m(hz(z))[0])))
              for g in ("val", "test") for z in [d[d.split == g]]]
    k = pd.read_csv(KOK / "metrics.csv").query("experiment=='D13'")
    r += [dict(girdi="D13 " + q["method"], split=q["split"], boyut=q["boyut"], **{c: q[c] for c in r[0] if c in k.columns and c not in ("split", "boyut")})
          for _, q in k.iterrows()]
    o = pd.DataFrame(r); o.to_csv(SON / "bonus_b3.csv", **Q)
    print("B3"); print(o[["girdi", "split", "boyut", "dengeli_dogruluk", "f1"]].round(3).to_string())
    print(d.groupby(["split", "sequence"])[["kare_ort", "ap_ortalama", "ap_std", "hucre_A", "hucre_B"]].mean().round(3).to_string())


def _b4(a):
    y, k = a
    e, t = etiket(y, k), oku(*k, "TRA").astype(np.int64)
    c = [(int(n), int(j), int(i)) for j in np.unique(t[t > 0])
         for i, n in zip(*np.unique(e[t == j], return_counts=True)) if i]
    iz, kul, r = set(), set(), []
    for n, j, i in sorted(c, reverse=True):
        if j not in iz and i not in kul:
            iz.add(j); kul.add(i)
            r.append(dict(method=y, sequence=k[0], frame=k[1], track=j, cell_id=i))
    return r, dict(method=y, sequence=k[0], frame=k[1], iz=len(np.unique(t)) - 1, eslesmeyen_iz=len(np.unique(t)) - 1 - len(iz),
                   eslesmeyen_nesne=int(e.max()) - len(kul))


def b4():
    with ProcessPoolExecutor(3) as h:
        s = list(h.map(_b4, [(y, k) for y in "AB" for k in kareler("test")], chunksize=4))
    m, n = pd.DataFrame([q for a, _ in s for q in a]), pd.DataFrame([b for _, b in s])
    tr = {q: set().union(*[set(np.unique(oku(*k, "TRA")).tolist()) - {0} for k in kareler("train", q)]) for q in ("01", "02")}
    te = {q: set().union(*[set(np.unique(oku(*k, "TRA")).tolist()) - {0} for k in kareler("test", q)]) for q in ("01", "02")}
    m["gelistirmede"] = [int(t in tr[q]) for q, t in zip(m.sequence, m.track)]
    z = m.merge(d07(), on=["method", "sequence", "frame", "cell_id"])
    m.to_csv(SON / "bonus_b4_eslesme.csv", **Q)
    r = [dict(method=y, kume=k, **olc(q)) for y, v in z.groupby("method") for k, q in
         (("tüm eşleşenler", v), ("ortak izler çıkarılmış", v[v.gelistirmede == 0])) if len(q)]
    o = pd.DataFrame(r); o.to_csv(SON / "bonus_b4.csv", **Q)
    print("B4 benzersiz test izi / geliştirmede de:", {q: (len(te[q]), len(te[q] & tr[q])) for q in te})
    print(n.groupby(["method", "sequence"])[["iz", "eslesmeyen_iz", "eslesmeyen_nesne"]].sum().to_string())
    print(o[["method", "kume", "n0", "n1", "dengeli_dogruluk", "duyarlilik", "f1"]].round(3).to_string())


if __name__ == "__main__":
    globals()[sys.argv[1]]()
