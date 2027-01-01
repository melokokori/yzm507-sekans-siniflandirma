"""D01-D16 (yönerge s.7-8, 18-19). Ölçek, doldurma, seçim ve merkezler yalnız geliştirmeden."""
import numpy as np
import pandas as pd

from .oznitelik import DOKU, SEKIL, YOGUNLUK
from .veri import kareler

TUM = YOGUNLUK + SEKIL + DOKU
NDOKU = ["n_" + k for k in DOKU]
HUCRE = {"D01": YOGUNLUK, "D02": SEKIL, "D03": DOKU, "D04": YOGUNLUK + SEKIL, "D05": YOGUNLUK + DOKU,
         "D06": SEKIL + DOKU, "D07": TUM, "D15": SEKIL + NDOKU}


def istatistik(X, y):
    """Fisher ve Cohen d, sınıf içi ddof=1."""
    a, b = X[y == 0], X[y == 1]
    m0, m1, s0, s1 = a.mean(), b.mean(), a.std(ddof=1), b.std(ddof=1)
    sp = np.sqrt(((len(a) - 1) * s0**2 + (len(b) - 1) * s1**2) / (len(a) + len(b) - 2))
    return pd.DataFrame(dict(n0=len(a), n1=len(b), ort0=m0, ss0=s0, medyan0=a.median(), ort1=m1, ss1=s1,
                             medyan1=b.median(), fisher=(m1 - m0) ** 2 / (s1**2 + s0**2 + 1e-12), cohen_d=(m1 - m0) / sp))


def sirala(X, y, esik=0.9):
    """Fisher sırası + |Spearman| >= 0,90 ertelemesi. Döner: istatistik tablosu, seçim sırası."""
    t = istatistik(X, y)
    sira = t.fisher.sort_values(ascending=False, kind="stable").index
    r = X.corr(method="spearman").abs()
    sec, ertele = [], []
    for k in sira:
        (ertele if any(r.loc[k, q] >= esik for q in sec) else sec).append(k)
    t["fisher_sira"] = t.fisher.rank(ascending=False, method="first").astype(int)
    t["ertelendi"] = t.index.isin(ertele).astype(int)
    son = sec + ertele
    t["secim_sira"] = [son.index(k) + 1 for k in t.index]
    return t, son


class Hazirlik:
    """inf->NA, tamamen eksik/sabit sütunu çıkar, geliştirme medyanıyla doldur."""

    def __init__(self, d, sutun):
        X = d[sutun].astype(float).replace([np.inf, -np.inf], np.nan)
        self.medyan = X.median()
        self.gecerli = [k for k in sutun if X[k].notna().any() and X[k].nunique() > 1]
        self.atilan = [k for k in sutun if k not in self.gecerli]

    def __call__(self, d):
        return d[self.gecerli].astype(float).replace([np.inf, -np.inf], np.nan).fillna(self.medyan[self.gecerli])


class Merkez:
    def __init__(self, X, y):
        self.k, self.m, self.s = list(X.columns), X.mean(), X.std(ddof=0)
        Z = (X - self.m) / self.s
        self.c = [Z[y == j].mean().to_numpy() for j in (0, 1)]

    def __call__(self, X):
        Z = ((X[self.k] - self.m) / self.s).to_numpy()
        d0, d1 = (np.linalg.norm(Z - c, axis=1) for c in self.c)
        return (d1 < d0).astype(int), d0, d1


def oyla(p, grup):
    """Çekirdek tahminlerinden kare kararı; liste split'ten gelir, boş kare = karar yok."""
    g = {k: v for k, v in p.groupby(["sequence", "frame"])}
    r = []
    for s, i in kareler(grup):
        o = dict(sequence=s, frame=i, label=int(s == "02"))
        q = g.get((s, i))
        if q is None:
            r.append(dict(**o, n0=0, n1=0, pred=np.nan, gerekce="karar yok"))
            continue
        n1 = int(q.pred.sum()); n0 = len(q) - n1
        a, b = q.d0.mean(), q.d1.mean()
        if n0 != n1:
            t, w = int(n1 > n0), "çoğunluk"
        elif a != b:
            t, w = int(b < a), "eşit oy, ortalama uzaklık"
        else:
            t, w = 0, "ikinci eşitlik"
        r.append(dict(**o, n0=n0, n1=n1, mean_d0=a, mean_d1=b, pred=t, gerekce=w))
    return pd.DataFrame(r)


def ozetle(d, hz, grup):
    """Kare başına 24 x (ortalama, ss ddof=0, medyan) = 72 sütun; boş kare satırı NA kalır."""
    # sabit sütunlar da yazılır (72 sütun tam); kare düzeyindeki Hazirlik onları ayrıca eler
    X = d[list(hz.medyan.index)].astype(float).replace([np.inf, -np.inf], np.nan).fillna(hz.medyan)
    g = X.groupby([d.sequence, d.frame])
    F = pd.concat([g.mean().add_suffix("_ort"), g.std(ddof=0).add_suffix("_ss"), g.median().add_suffix("_med")], axis=1)
    F = F.reindex(pd.MultiIndex.from_tuples(kareler(grup), names=["sequence", "frame"])).reset_index()
    F.insert(2, "label", (F.sequence == "02").astype(int))
    return F


def dengeli(y, p):
    """Karar yok (NA) = kendi sınıfında kaçırılmış örnek."""
    return float(np.mean([(p[y == j] == j).mean() for j in (0, 1)]))


def deneyler(tablo):
    """tablo: {grup: çekirdek tablosu} ('train','val',...; kenar nesneleri ayıklanmış). -> tahminler, seçim, kareler"""
    tr = tablo["train"]
    y = tr.label
    hepsi = []

    def hucre(ad, X_tr, hz, fn=None):
        m = fn or Merkez(X_tr, y)
        cik = {}
        for g, d in tablo.items():
            if g == "train":
                continue
            p, d0, d1 = m(hz(d))
            q = d[["sequence", "frame", "cell_id", "label"]].assign(pred=p, d0=d0, d1=d1)
            cik[g] = q
            hepsi.append(q.assign(experiment=ad, unit="cekirdek", split=g, boyut=len(getattr(m, "k", [1]))))
        return cik

    def kare(ad, cik, boyut):
        for g, q in cik.items():
            hepsi.append(q.assign(experiment=ad, unit="kare", split=g, boyut=boyut))

    for ad in ("D01", "D02", "D03", "D04", "D05", "D06", "D07"):
        hz = Hazirlik(tr, HUCRE[ad])
        hucre(ad, hz(tr), hz)
    hz = Hazirlik(tr, TUM)
    X = hz(tr)
    sec, son = sirala(X, y)
    oy = {}
    for ad, n in (("D08", 10), ("D09", 5), ("D10", 3)):
        c = hucre(ad, X[son[:n]], hz)
        oy[n] = {g: oyla(q, g) for g, q in c.items()}
    k = sec.fisher.idxmax()
    m0, m1 = X[k][y == 0].mean(), X[k][y == 1].mean()
    esik = (m0 + m1) / 2

    def tek(Z):
        v = Z[k].to_numpy()
        return ((v > esik) if m1 > m0 else (v < esik)).astype(int), np.abs(v - m0), np.abs(v - m1)

    hucre("D11", X, hz, tek)
    val = {n: dengeli(o["val"].label, o["val"].pred) for n, o in oy.items()}
    n12 = min(val, key=lambda n: (-val[n], n))
    kare("D12", oy[n12], n12)

    F = {g: ozetle(d, hz, g) for g, d in tablo.items()}
    fs = [c for c in F["train"].columns if c not in ("sequence", "frame", "label")]
    ft = F["train"].dropna(subset=fs[:1])
    hk = Hazirlik(ft, fs)
    Xk = hk(ft)
    ksec, kson = sirala(Xk, ft.label)
    for ad, s in (("D13", hk.gecerli), ("D14", kson[:10])):
        m = Merkez(Xk[s], ft.label)
        cik = {}
        for g, d in F.items():
            if g == "train":
                continue
            p, d0, d1 = m(hk(d))
            bos = d[fs[0]].isna().to_numpy()
            p = np.where(bos, np.nan, p)
            cik[g] = d[["sequence", "frame", "label"]].assign(pred=p, mean_d0=d0, mean_d1=d1)
        kare(ad, cik, len(s))
    hz15 = Hazirlik(tr, HUCRE["D15"])
    c15 = hucre("D15", hz15(tr), hz15)
    kare("D16", {g: oyla(q, g) for g, q in c15.items()}, len(hz15.gecerli))
    bilgi = dict(D11=dict(oznitelik=k, esik=float(esik), yuksek_sinif=int(m1 > m0)), D12=dict(secilen=n12, val=val),
                 atilan=hz.atilan, atilan_kare=hk.atilan, secilen10=son[:10], kare_secilen10=kson[:10])
    secim = pd.concat([sec.assign(duzey="cekirdek"), ksec.assign(duzey="kare")]).rename_axis("oznitelik").reset_index()
    return pd.concat(hepsi, ignore_index=True), secim, F, bilgi
