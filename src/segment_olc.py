"""segmentation.csv: kare başına maske (ST; GT yalnız kapsamı tam karelerde) ve sayım (TRA) ölçütleri.

GT kapsamı: GT/SEG'deki nesne sayısı TRA'daki çekirdek sayısına eşitse kare tam açıklamalı kabul edilir.
"""
import csv
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd

from .nesneler import CONFIG
from .segment import temizle
from .temizlik_secimi import maske
from .veri import KOK, kareler, oku, yollar


def piksel(p, r, ad):
    tp, fp, fn = int((p & r).sum()), int((p & ~r).sum()), int((~p & r).sum())
    o = lambda a, b: a / b if b else np.nan
    return {f"dice_{ad}": o(2 * tp, 2 * tp + fp + fn), f"iou_{ad}": o(tp, tp + fp + fn),
            f"kesinlik_{ad}": o(tp, tp + fp), f"duyarlilik_{ad}": o(tp, tp + fn)}


def isle(a):
    y, g, (s, i) = a
    cv2.setNumThreads(1)
    ham = maske(y, s, i)
    e = temizle(ham, **CONFIG["segmentasyon"][y]["temizlik"])
    tra = len(np.unique(oku(s, i, "TRA"))) - 1
    st = oku(s, i, "ST") > 0
    r = dict(method=y, split=g, sequence=s, frame=i, ref_count=tra, count=int(e.max()), error=int(e.max()) - tra,
             dice_ST_once=piksel(ham, st, "q")["dice_q"], **piksel(e > 0, st, "ST"), gt_nesne=np.nan, gt_tam=0)
    if yollar(s, i)["GT"].exists():
        gt = oku(s, i, "GT")
        r["gt_nesne"] = len(np.unique(gt)) - 1
        r["gt_tam"] = int(r["gt_nesne"] == tra)
        if r["gt_tam"]:
            r |= piksel(e > 0, gt > 0, "GT")
    return r


def main():
    is_ = [(y, g, k) for y in "AB" for g in ("val", "test") for k in kareler(g)]
    with ProcessPoolExecutor(3) as h:
        d = pd.DataFrame(h.map(isle, is_, chunksize=4))
    d.to_csv(KOK / "segmentation.csv", index=False, quoting=csv.QUOTE_NONNUMERIC)
    def oz(q):
        h = q.error
        return pd.Series(dict(n=len(q), dice_ST=q.dice_ST.mean(), iou_ST=q.iou_ST.mean(), kes=q.kesinlik_ST.mean(),
            duy=q.duyarlilik_ST.mean(), MAE=h.abs().mean(), RMSE=(h**2).mean()**.5, bias=h.mean(), tam=(h == 0).mean(),
            n_GT=q.gt_tam.sum(), dice_GT=q.dice_GT.mean()))
    k = ["dice_ST", "iou_ST", "kesinlik_ST", "duyarlilik_ST", "error", "gt_tam", "dice_GT"]
    for b in (["split", "method", "sequence"], ["split", "method"]):
        print(d.groupby(b)[k].apply(oz).round(3).to_string())
    print(d[(d.method == "A") & d.gt_nesne.notna()][["split", "sequence", "frame", "gt_nesne", "ref_count"]].to_string(index=False))


if __name__ == "__main__":
    main()
