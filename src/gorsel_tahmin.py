"""Kontrol incelemesi 1: görsel tahmin sayfası (yönerge s.9). Sayısal sonuçlardan ÖNCE yapılır.

Sekans başına 5 doğrulama karesi seed ile seçilir, karıştırılır ve 1-10 diye numaralanır.
Anahtar ayrı dosyaya yazılır, ekrana basılmaz. Tüm kareler aynı gösterim aralığını kullanır.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .veri import KOK, SEED, kareler, oku


def main():
    ozel = KOK / "ozel"
    ozel.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    ornek = [kareler("train", s)[rng.integers(49)] for s in ("01", "02")]
    sec = [kareler("val", s)[j] for s in ("01", "02") for j in rng.choice(16, 5, replace=False)]
    sec = [sec[j] for j in rng.permutation(10)]
    ust = max(np.percentile(oku(*k), 99.5) for k in ornek)

    fig, ax = plt.subplots(1, 2, figsize=(16, 8.6))
    for a, k in zip(ax, ornek):
        a.imshow(oku(*k), cmap="gray", vmin=0, vmax=ust)
        a.set_title(f"ETİKETLİ ÖRNEK: sekans {k[0]}", fontsize=18)
        a.axis("off")
    fig.tight_layout()
    fig.savefig(ozel / "gorsel_tahmin_1_ornekler.png", dpi=90)

    fig, ax = plt.subplots(2, 5, figsize=(25, 10.8))
    for n, (a, k) in enumerate(zip(ax.flat, sec), 1):
        a.imshow(oku(*k), cmap="gray", vmin=0, vmax=ust)
        a.set_title(f"Kare {n}", fontsize=20)
        a.axis("off")
    fig.tight_layout()
    fig.savefig(ozel / "gorsel_tahmin_2_sorular.png", dpi=90)
    pd.DataFrame([dict(no=n, sequence=s, frame=i) for n, (s, i) in enumerate(sec, 1)]).to_csv(
        ozel / "gorsel_tahmin_ANAHTAR.csv", index=False)
    print("tamam, gösterim üst sınırı", ust)


if __name__ == "__main__":
    main()
