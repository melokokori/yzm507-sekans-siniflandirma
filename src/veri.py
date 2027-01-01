"""Yollar, görüntü okuma ve sabit zaman blokları (yönerge s.2)."""
from pathlib import Path

import cv2
import numpy as np

KOK = Path(__file__).resolve().parent.parent
VERI = KOK / "veri" / "Fluo-N2DH-GOWT1"
SEKANSLAR = ("01", "02")
KARE_SAYISI = 92
SON_BES = "09019"
SEED = int(SON_BES) + 2026  # 11045


def grup(i):
    if i <= 16:
        return "test"
    if 22 <= i <= 37:
        return "val"
    if i >= 43:
        return "train"
    return "buffer"


def yollar(s, i):
    return {
        "ham": VERI / s / f"t{i:03d}.tif",
        "ST": VERI / f"{s}_ST" / "SEG" / f"man_seg{i:03d}.tif",
        "GT": VERI / f"{s}_GT" / "SEG" / f"man_seg{i:03d}.tif",
        "TRA": VERI / f"{s}_GT" / "TRA" / f"man_track{i:03d}.tif",
    }


def oku(s, i, tur="ham"):
    yol = yollar(s, i)[tur]
    # cv2.imread Windows'ta ASCII dışı yolda başarısız olur; imdecode her yolda çalışır
    a = cv2.imdecode(np.fromfile(yol, np.uint8), cv2.IMREAD_UNCHANGED)
    if a is None:
        raise OSError(f"okunamadı: {yol}")
    return a


def kareler(ad, s=None):
    return [(q, i) for q in SEKANSLAR if s in (None, q) for i in range(KARE_SAYISI) if grup(i) == ad]
