"""24 öznitelik: 8 yoğunluk + 8 şekil + 8 GLCM (yönerge s.5-6, 18). A ve B için ortak."""
import numpy as np
from scipy import stats
from skimage import measure

YOGUNLUK = ["ortalama", "medyan", "std", "minimum", "maksimum", "carpiklik", "basiklik", "entropi"]
SEKIL = ["alan", "cevre", "dairesellik", "dis_merkezlik", "doluluk", "buyuk_eksen", "kucuk_eksen", "eksen_orani"]
DOKU = ["kontrast", "farklilik", "homojenlik", "enerji", "asm", "korelasyon", "ortak_entropi", "en_yuksek_olasilik"]
YONLER = ((0, 1), (-1, 1), (-1, 0), (-1, -1))  # 0, 45, 90, 135 derece


def entropi(p):
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def yogunluk(v, lo, hi):
    """v: maske içi pikseller (float). Histogram aralığı ortak [lo, hi], 256 kutu."""
    sabit = v.min() == v.max()
    h = np.histogram(np.clip(v, lo, hi), bins=256, range=(lo, hi))[0]
    return [v.mean(), np.median(v), v.std(), v.min(), v.max(),
            np.nan if sabit or v.size < 3 else stats.skew(v, bias=False),
            np.nan if sabit or v.size < 4 else stats.kurtosis(v, fisher=True, bias=False),
            entropi(h / h.sum())]


def sekil(r):
    """r: skimage RegionProperties. Sıfır payda -> NA."""
    a, c = float(r.area), float(r.perimeter)
    b, k = float(r.axis_major_length), float(r.axis_minor_length)
    return [a, c, 4 * np.pi * a / c**2 if c > 0 else np.nan, float(r.eccentricity), float(r.solidity),
            b, k, b / k if k > 0 else np.nan]


def kuantala(x, lo, hi, L):
    u = np.clip((x - lo) / (hi - lo), 0, 1)
    return np.minimum(L - 1, np.floor(L * u)).astype(np.int64)


def glcm(q, m, L, yon, d):
    """Yalnız iki ucu da maske içindeki çiftler; simetrik ve toplamı 1. Çift yoksa None."""
    dy, dx = yon[0] * d, yon[1] * d
    H, W = m.shape
    if abs(dy) >= H or abs(dx) >= W:
        return None
    y0, y1 = max(0, -dy), min(H, H - dy)
    x0, x1 = max(0, -dx), min(W, W - dx)
    ic = m[y0:y1, x0:x1] & m[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
    if not ic.any():
        return None
    a = q[y0:y1, x0:x1][ic]
    b = q[y0 + dy:y1 + dy, x0 + dx:x1 + dx][ic]
    P = np.bincount(a * L + b, minlength=L * L).reshape(L, L).astype(float)
    P += P.T
    return P / P.sum()


def doku(q, m, L=32, d=1):
    """Dört yönün ölçülerinin geçerli yönler üzerinden eşit ağırlıklı ortalaması."""
    i, j = np.indices((L, L))
    f = (i - j).astype(float)
    sonuc = []
    for yon in YONLER:
        P = glcm(q, m, L, yon, d)
        if P is None:
            continue
        asm = (P**2).sum()
        mu = (i * P).sum()  # simetrik: iki kenar dağılımı aynı
        var = ((i - mu) ** 2 * P).sum()
        kor = ((i - mu) * (j - mu) * P).sum() / var if var > 1e-12 else np.nan
        sonuc.append([(f**2 * P).sum(), (np.abs(f) * P).sum(), (P / (1 + f**2)).sum(), np.sqrt(asm), asm,
                      kor, entropi(P), P.max()])
    if not sonuc:
        return [np.nan] * 8
    s = np.array(sonuc)
    return [float(k[~np.isnan(k)].mean()) if (~np.isnan(k)).any() else np.nan for k in s.T]


def cikar(ham, etiket, lo, hi, L=32, d=1):
    """Karedeki her nesne için bir sözlük: kimlik, 24 öznitelik ve D15'in 8 normalize doku değeri."""
    x = ham.astype(float)
    satir = []
    for r in measure.regionprops(etiket):
        sl, m = r.slice, r.image
        kirp = x[sl]
        v = kirp[m]
        s = dict(cell_id=int(r.label), cy=float(r.centroid[0]), cx=float(r.centroid[1]),
                 bbox="-".join(map(str, r.bbox)))
        s.update(zip(YOGUNLUK, yogunluk(v, lo, hi)))
        s.update(zip(SEKIL, sekil(r)))
        s.update(zip(DOKU, doku(kuantala(kirp, lo, hi, L), m, L, d)))
        a, b = v.min(), v.max()
        n = [np.nan] * 8 if a == b else doku(kuantala(kirp, a, b, 32), m, 32, 1)
        s.update(zip(["n_" + k for k in DOKU], n))
        satir.append(s)
    return satir
