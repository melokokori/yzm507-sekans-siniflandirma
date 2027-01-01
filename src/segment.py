"""Yöntem A (vizedeki klasik hat) ve A/B için ortak maske temizliği + nesne ayırma."""
import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage import feature, measure, morphology, segmentation


def klasik_maske(img):
    """Vize Pipeline B (E13): Gauss 3x3 -> yerel ortalama eşik (blok 101, C=2)."""
    g = cv2.GaussianBlur(img, (3, 3), 0)
    return cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 101, -2.0) > 0


def _disk(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def temizle(maske, ac=0, kapa=0, doldur=False, min_alan=300, ayir=0):
    """İkili maske -> etiket görüntüsü. ayir: watershed tohumları arası en az uzaklık (0: kapalı)."""
    m = maske.astype(np.uint8)
    if kapa:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, _disk(kapa))
    if doldur:
        m = ndi.binary_fill_holes(m).astype(np.uint8)
    if ac:
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, _disk(ac))
    e = measure.label(m, connectivity=2)
    e = morphology.remove_small_objects(e, max_size=min_alan - 1)
    if ayir:
        u = cv2.GaussianBlur(cv2.distanceTransform((e > 0).astype(np.uint8), cv2.DIST_L2, 5), (0, 0), 2)
        t = feature.peak_local_max(u, min_distance=ayir, labels=e, exclude_border=False)
        iz = np.zeros(e.shape, np.int32)
        iz[tuple(t.T)] = np.arange(1, len(t) + 1)
        e = segmentation.watershed(-u, iz, mask=e > 0)
        e = morphology.remove_small_objects(e, max_size=min_alan - 1)
    return segmentation.relabel_sequential(e)[0]
