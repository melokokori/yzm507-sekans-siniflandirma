"""Şekiller. Veri görüntüsü içermeyenler figures/, içerenler ozel/sekil/ (depoya konmaz)."""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from skimage.segmentation import find_boundaries

from .kontrol import etiket
from .temizlik_secimi import maske
from .veri import KOK, SEKANSLAR, oku

S = {"01": "#257de0", "02": "#f47230"}  # sekans renkleri
Y = {"A": "#00b894", "B": "#6a4ce2"}  # yöntem renkleri
YAD = {"A": "A (klasik)", "B": "B (U-Net)"}
MAVI = LinearSegmentedColormap.from_list("m", ["#ffffff", "#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])
IKI = LinearSegmentedColormap.from_list("i", ["#257de0", "#efefef", "#f47230"])
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c2c2c2",
                     "text.color": "#191919", "axes.labelcolor": "#666666", "xtick.color": "#666666",
                     "ytick.color": "#666666", "axes.titlesize": 9.5, "legend.frameon": False, "lines.linewidth": 1.8})
F, O = KOK / "figures", KOK / "ozel" / "sekil"
AD = {"ortalama": "Ortalama", "homojenlik": "Homojenlik", "alan": "Alan (piksel²)", "farklilik": "Farklılık",
      "carpiklik": "Çarpıklık"}


def kaydet(f, yol, dpi=200):
    yol.parent.mkdir(parents=True, exist_ok=True)
    f.savefig(yol, dpi=dpi, bbox_inches="tight", facecolor="white"); plt.close(f); print(yol.name)


def izgara(a, e="y"):
    a.grid(axis=e, color="#e7e7e7", lw=0.7); a.set_axisbelow(True)


def csv(ad):
    return pd.read_csv(KOK / ad, dtype={"sequence": str})


def hucre():
    d = csv("cells.csv")
    return d[(d.border == 0) & (d.split == "train")]


def akis():
    f, a = plt.subplots(figsize=(7.2, 4.9)); a.axis("off"); a.set(xlim=(0, 10), ylim=(0, 10))
    def k(x, y, w, t, r="#666666", h=0.95):
        a.add_patch(plt.Rectangle((x, y), w, h, fc="white", ec=r, lw=1.4)); a.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=6.6)
    def ok(x0, y0, x1, y1):
        a.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color="#666666", lw=1))
    k(1.2, 9, 7.6, "Ham kareler (01, 02) · sabit zaman blokları: test, doğrulama, geliştirme")
    k(0.2, 7.4, 4.5, "A: Gauss 3×3 → yerel ortalama eşik\n(blok 101, C = 2), vize ayarı", Y["A"])
    k(5.3, 7.4, 4.5, "B: 256×256 yamalar → U-Net (ST ile eğitim)\n→ olasılık ≥ 0,50 → kare birleştirme", Y["B"])
    k(1.2, 5.8, 7.6, "Ortak temizlik: delik doldurma → alan < 300 px silme → uzaklık + watershed (12 px)")
    k(1.2, 4.2, 7.6, "Çekirdek başına 24 öznitelik (8 yoğunluk, 8 şekil, 8 GLCM) + D15 için 8 normalize GLCM\nA ve B için ayrı tablo; kenara değen çekirdekler hariç")
    k(1.2, 2.6, 7.6, "Geliştirmede: medyan doldurma, z ölçekleme, Fisher + Spearman seçimi, sınıf merkezleri")
    k(0.2, 1.0, 4.5, "Çekirdek kararı: D01–D11, D15"); k(5.3, 1.0, 4.5, "Kare kararı: D12–D14, D16")
    for q in ((4, 9, 2.5, 8.35), (6, 9, 7.5, 8.35), (2.5, 7.4, 3.5, 6.75), (7.5, 7.4, 6.5, 6.75), (5, 5.8, 5, 5.15),
              (5, 4.2, 5, 3.55), (3.5, 2.6, 2.5, 1.95), (6.5, 2.6, 7.5, 1.95), (4.7, 1.47, 5.3, 1.47)):
        ok(*q)
    kaydet(f, F / "akis.png")


def egitim():
    t = pd.read_csv(KOK / "training.csv")
    f, ax = plt.subplots(1, 2, figsize=(7.2, 2.5))
    for a, k, b in zip(ax, ("loss", "dice"), ("BCE + Dice kaybı", "Dice (ST)")):
        for p, r, n in (("train", "#257de0", "Eğitim"), ("val", "#f47230", "Doğrulama")):
            a.plot(t.epoch, t[f"{p}_{k}"], "o-", ms=5, color=r, label=n)
        a.axvline(1, color="#666666", ls=":", lw=1.2); a.set(title=b, xlabel="Epoch", xticks=t.epoch); izgara(a)
    ax[1].legend(loc="lower right"); ax[0].legend(); f.tight_layout(); kaydet(f, F / "egitim.png")


def sayim():
    d = csv("segmentation.csv"); d = d[d.split == "test"]
    f, ax = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
    for a, s in zip(ax, SEKANSLAR):
        q = d[d.sequence == s]
        r = q[q.method == "A"]; a.plot(r.frame, r.ref_count, color="#191919", ls="--", lw=1.5, label="Referans (TRA)")
        for y in "AB":
            r = q[q.method == y]; a.plot(r.frame, r["count"], "o-", ms=4, color=Y[y], label=YAD[y])
        a.set(title=f"Sekans {s}, test", xlabel="Kare", xticks=range(0, 17, 4)); izgara(a)
    ax[0].set_ylabel("Çekirdek sayısı"); ax[0].legend(loc="upper left", fontsize=8); f.tight_layout(); kaydet(f, F / "sayim.png")


def dagilim():
    d = hucre(); f, ax = plt.subplots(2, 3, figsize=(7.2, 4.6), gridspec_kw={"height_ratios": [2, 1]})
    d = d[d.method == "A"]
    for j, o in enumerate(("ortalama", "alan", "homojenlik")):
        k = np.linspace(d[o].min(), d[o].quantile(0.995), 36)
        for s in SEKANSLAR:
            ax[0, j].hist(d[d.sequence == s][o], k, density=True, histtype="stepfilled", alpha=0.35, color=S[s], label=f"Sekans {s}")
            ax[0, j].hist(d[d.sequence == s][o], k, density=True, histtype="step", color=S[s], lw=1.5)
        b = ax[1, j].boxplot([d[d.sequence == s][o] for s in SEKANSLAR], orientation="horizontal", widths=0.55, patch_artist=True,
                             tick_labels=SEKANSLAR, flierprops=dict(marker=".", ms=2, mec="#9c9c9c"), medianprops=dict(color="#191919"))
        for p, s in zip(b["boxes"], SEKANSLAR):
            p.set(facecolor=S[s], alpha=0.6, edgecolor=S[s])
        ax[0, j].set(title=AD[o], yticks=[]); ax[1, j].set_xlim(ax[0, j].get_xlim())
    ax[0, 2].legend(fontsize=8); ax[0, 0].set_ylabel("Yoğunluk (olasılık)"); ax[1, 0].set_ylabel("Sekans")
    f.tight_layout(); kaydet(f, F / "dagilim.png")


def sacilim():
    d = hucre(); f, ax = plt.subplots(1, 2, figsize=(7.2, 3), sharex=True, sharey=True)
    for a, y in zip(ax, "AB"):
        q = d[d.method == y].sample(frac=1, random_state=11045)
        a.scatter(q.homojenlik, q.carpiklik, s=7, c=q.sequence.map(S), alpha=0.5, lw=0)
        a.set(title=YAD[y], xlabel="Homojenlik", ylim=(-1.5, 3)); izgara(a, "both")
    for s in SEKANSLAR:
        ax[0].scatter([], [], c=S[s], label=f"Sekans {s}")
    ax[0].legend(fontsize=8, loc="upper left"); ax[0].set_ylabel("Çarpıklık"); f.tight_layout(); kaydet(f, F / "sacilim.png")


def korelasyon():
    from .siniflandir import TUM
    d = hucre(); f, ax = plt.subplots(1, 2, figsize=(7.4, 4), sharey=True)
    for a, y in zip(ax, "AB"):
        r = d[d.method == y][TUM].corr(method="spearman"); h = a.imshow(np.ma.masked_invalid(r), cmap=IKI, vmin=-1, vmax=1)
        a.set_xticks(range(24), TUM, rotation=90, fontsize=6); a.set_yticks(range(24), TUM, fontsize=6); a.set_title(YAD[y])
        for v in (7.5, 15.5):
            a.axhline(v, color="white", lw=2); a.axvline(v, color="white", lw=2)
    f.colorbar(h, ax=ax, shrink=0.7, label="Spearman ρ"); kaydet(f, F / "korelasyon.png")


def siralama():
    s = pd.read_csv(KOK / "selection.csv"); s = s[s.duzey == "cekirdek"]
    f, ax = plt.subplots(1, 2, figsize=(7.2, 2.9), sharex=True)
    for a, y in zip(ax, "AB"):
        q = s[s.method == y].nlargest(10, "fisher")[::-1]
        a.barh(q.oznitelik, q.fisher, height=0.62, color=Y[y])
        for i, (v, n) in enumerate(zip(q.fisher, q.secim_sira)):
            a.text(v + 0.015, i, f"{v:.2f}".replace(".", ",") + (f"  (seçim {n})" if n <= 10 else ""), va="center", fontsize=7)
        a.set(title=YAD[y], xlabel="Fisher puanı", xlim=(0, 1.5)); izgara(a, "x")
    f.tight_layout(); kaydet(f, F / "siralama.png")


def karisiklik():
    m = pd.read_csv(KOK / "metrics.csv"); m = m[m.split == "test"].set_index(["method", "experiment"])
    E = ["D06", "D07", "D15", "D12", "D14", "D16"]; f, ax = plt.subplots(2, 6, figsize=(7.4, 3))
    for i, y in enumerate("AB"):
        for j, e in enumerate(E):
            r = m.loc[(y, e)]; k = np.array([[r.g0t0, r.g0t1, r.karar_yok0], [r.g1t0, r.g1t1, r.karar_yok1]])
            a = ax[i, j]; kare = r.unit == "kare"; k = k if kare else k[:, :2]
            a.imshow(k / k.sum(1, keepdims=True), cmap=MAVI, vmin=0, vmax=1, aspect="auto")
            for (u, v), n in np.ndenumerate(k):
                a.text(v, u, int(n), ha="center", va="center", fontsize=8, color="white" if n / k[u].sum() > 0.55 else "#191919")
            a.set_xticks(range(k.shape[1]), ["01", "02", "yok"][:k.shape[1]], fontsize=7); a.set_yticks([0, 1], ["01", "02"] if j == 0 else ["", ""], fontsize=7)
            a.set_title(f"{y}-{e}", fontsize=8.5); a.tick_params(length=0)
            for p in a.spines.values(): p.set_visible(False)
        ax[i, 0].set_ylabel("Gerçek", fontsize=8)
    f.supxlabel("Tahmin", fontsize=8, color="#666666"); f.tight_layout(); kaydet(f, F / "karisiklik.png")


def deneyler():
    m = pd.read_csv(KOK / "metrics.csv"); f, ax = plt.subplots(1, 2, figsize=(7.2, 3.4), gridspec_kw={"width_ratios": [3, 1.1]}, sharey=True)
    for a, u, b in zip(ax, ("cekirdek", "kare"), ("Çekirdek düzeyi", "Kare düzeyi")):
        q = m[(m.unit == u) & (m.split == "test")]; e = sorted(q.experiment.unique())
        for dx, y in ((-0.2, "A"), (0.2, "B")):
            v = q[q.method == y].set_index("experiment").dengeli_dogruluk[e]
            a.bar(np.arange(len(e)) + dx, v, 0.36, color=Y[y], label=YAD[y])
        a.axhline(0.5, color="#191919", ls="--", lw=1); a.set_xticks(range(len(e)), e, fontsize=7.5); a.set(title=b, ylim=(0, 1.02)); izgara(a)
    ax[0].set_ylabel("Dengeli doğruluk (test)"); ax[0].legend(fontsize=8, loc="upper left"); ax[0].set_xlim(-0.6, 12.3); ax[0].text(12.25, 0.51, "şans", ha="right", fontsize=7.5)
    f.tight_layout(); kaydet(f, F / "deneyler.png")


# ---- veri görüntüsü içeren şekiller (özel)
def goster(a, x, t="", ust=60):
    a.imshow(x, cmap="gray", vmin=0, vmax=ust if x.dtype != bool else 1); a.set_title(t, fontsize=7.5); a.set_xticks([]); a.set_yticks([])
    for p in a.spines.values(): p.set_visible(False)


def maskeler():
    f, ax = plt.subplots(2, 6, figsize=(7.6, 2.75))
    for n, (r, k) in enumerate(zip(ax, (("01", 8), ("02", 8)))):
        ic = [oku(*k), oku(*k, "ST") > 0, maske("A", *k), etiket("A", k) > 0, maske("B", *k), etiket("B", k) > 0]
        for a, x, t in zip(r, ic, ("Ham", "Referans (ST)", "A, temizlik öncesi", "A, sonrası", "B, temizlik öncesi", "B, sonrası")):
            goster(a, x, t if n == 0 else "")
        r[0].set_ylabel(f"{k[0]} / t{k[1]:03d}", fontsize=8)
    f.tight_layout(pad=0.3); kaydet(f, O / "maskeler.png", 220)


def hatalar():
    h = csv("sonuclar/hata_turleri.csv"); h = h[h.split == "test"]
    p = csv("predictions.csv"); p = p[(p.split == "test") & (p.experiment == "D15") & (p.pred != p.label)]
    c = csv("cells.csv")[["method", "sequence", "frame", "cell_id", "cy", "cx"]]; p = p.merge(c, on=["method", "sequence", "frame", "cell_id"])
    p["em"] = (p.d0 - p.d1).abs(); p = p.sort_values("em", ascending=False)
    f, ax = plt.subplots(2, 4, figsize=(7.4, 4.5)); W = 75
    for r, y in zip(ax, "AB"):
        sec = [h[(h.method == y) & (h.tur == t)].iloc[lambda d: [len(d) // 2]].iloc[0] for t in ("kacirilan", "parcalanmis", "fazladan")] + [p[p.method == y].iloc[0]]
        for a, q, t in zip(r, sec, ("Kaçırılan", "Parçalanmış", "Fazladan", "Yanlış sınıf (D15)")):
            k = (q.sequence, int(q.frame)); cy, cx = (int(np.clip(v, W, 1023 - W)) for v in (q.cy, q.cx)); s = np.s_[cy - W:cy + W, cx - W:cx + W]
            x = oku(*k)[s]; goster(a, x, f"{y}: {t}\n{k[0]}/t{k[1]:03d}", max(12, np.percentile(x, 99.7)))
            g = np.ma.masked_equal(find_boundaries(etiket(y, k)[s]).astype(int), 0); a.imshow(g, cmap=LinearSegmentedColormap.from_list("k", [Y[y]] * 2))
            a.plot(q.cx - cx + W, q.cy - cy + W, "+", color="#f2a600", ms=9, mew=1.6)
    f.tight_layout(pad=0.4, h_pad=1.5); kaydet(f, O / "hatalar.png", 220)


if __name__ == "__main__":
    for ad in sys.argv[1:] or ("akis egitim sayim dagilim sacilim korelasyon siralama karisiklik deneyler maskeler hatalar".split()):
        globals()[ad]()
