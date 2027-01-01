"""Rapor: tablolar ve metindeki sayılar CSV'lerden gelir -> rapor/Rapor.html -> Rapor.pdf (Edge headless)."""
import base64
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

KOK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KOK))
from src.oznitelik import DOKU, SEKIL, YOGUNLUK  # noqa: E402

EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"


def csv(a):
    return pd.read_csv(KOK / a, dtype={"sequence": str})


def f(x, n=3):
    return "NA" if pd.isna(x) else f"{x:.{n}f}".replace(".", ",").replace("-", "−")


def tab(no, baslik, kol, sat, sinif=""):
    return (f'<table class="{sinif}"><caption><b>Tablo {no}.</b> {baslik}</caption><thead><tr>' + "".join(f"<th>{k}</th>" for k in kol)
            + "</tr></thead><tbody>" + "".join("<tr>" + "".join(f"<td>{v}</td>" for v in r) + "</tr>" for r in sat) + "</tbody></table>")


def sek(no, yol, yazi, w=100):
    b = base64.b64encode((KOK / yol).read_bytes()).decode()
    return f'<figure><img style="width:{w}%" src="data:image/png;base64,{b}"><figcaption><b>Şekil {no}.</b> {yazi}</figcaption></figure>'


M, SG, SP, C, SEL, P = (csv(a) for a in ("metrics.csv", "segmentation.csv", "split.csv", "cells.csv", "selection.csv", "predictions.csv"))
m = M.set_index(["method", "experiment", "split"])
GR = {"train": "Geliştirme", "val": "Doğrulama", "test": "Test", "buffer": "Tampon"}
T = {}

r = []
for s in ("01", "02"):
    for g in ("test", "val", "train", "buffer"):
        q = SP[(SP.sequence == s) & (SP.split == g)]
        c = [str(((C.method == y) & (C.sequence == s) & (C.split == g) & (C.border == 0)).sum()) if g != "buffer" else "–" for y in "AB"]
        r.append([s, GR[g], len(q), int(q.tra_count.sum()), *c, int(q.gt_seg.sum()), int(q.st_seg.sum()), int((q.vize_rolu.fillna("") != "").sum())])
T["veri"] = tab(1, "Veri grupları. Referans: TRA çekirdek sayısı toplamı. A ve B: kenara değmeyen, öznitelik tablosuna giren çekirdekler. Son sütun vizede kullanılmış kare sayısıdır.",
                ["Sekans", "Grup", "Kare", "Referans", "A çekirdek", "B çekirdek", "GT/SEG", "ST/SEG", "Vize karesi"], r)
k = csv("sonuclar/iz_kesisimi.csv")
T["iz"] = tab(2, "TRA iz kimliklerinin bloklar arasındaki kesişimi.", ["Sekans", "Gruplar", "İz (ilk)", "İz (ikinci)", "Ortak", "İlk gruptaki oran"],
              [[q.sequence, f"{GR[q.grup_a]} – {GR[q.grup_b]}", q.iz_a, q.iz_b, q.ortak, f(q.ortak_a_orani, 2)] for q in k.itertuples()])
r = []
for y in "AB":
    t = csv(f"sonuclar/temizlik_{y}.csv")
    for ad, kos in (("Vize ayarı (alan < 300 silme)", (False, 0)), ("+ delik doldurma", (True, 0)), ("<b>+ watershed 12 (seçilen)</b>", (True, 12)), ("+ watershed 18", (True, 18))):
        q = t[(t.ac == 0) & (t.kapa == 0) & (t.min_alan == 300) & (t.doldur == kos[0]) & (t.ayir == kos[1])].iloc[0]
        r.append([y, ad, f(q.dice), f(q.mae, 2), f(q.bias, 2), f(q.mae_01, 2), f(q.mae_02, 2)])
T["temizlik"] = tab(3, "Maske temizliği, 32 doğrulama karesi (Dice: ST, sayım: TRA). 25 ayarın tamamı <code>sonuclar/temizlik_*.csv</code> dosyasındadır.",
                    ["Yöntem", "Ayar", "Dice", "MAE", "Yanlılık", "MAE 01", "MAE 02"], r)
r = []
for g in ("val", "test"):
    for s in ("01", "02", "01+02"):
        for y in "AB":
            q = SG[(SG.split == g) & (SG.method == y)]
            q = q if s == "01+02" else q[q.sequence == s]
            e = q.error
            r.append([GR[g], y, s, len(q)] + [f(q[c + "_ST"].mean()) for c in ("dice", "iou", "kesinlik", "duyarlilik")]
                     + [f(e.abs().mean(), 2), f((e**2).mean() ** .5, 2), f(e.mean(), 2), f((e == 0).mean(), 2), f(q.ms.mean(), 0)])
T["seg"] = tab(5, "Segmentasyon ve sayım. Maske ölçütlerinin referansı ST, sayımın referansı TRA'dır; ikisi de aynı n karede hesaplanmıştır. Süre: maske + temizlik, CPU, dosya okuma hariç.",
               ["Grup", "Yön.", "Sekans", "n", "Dice", "IoU", "Kesinlik", "Duyarlılık", "MAE", "RMSE", "Yanlılık", "Tam eşleşme", "ms/kare"], r, "kucuk")
g = csv("sonuclar/glcm_deneyi.csv")
T["glcm"] = tab(4, "GLCM ayar deneyi: geliştirmeden seed ile seçilen sekans başına 4 kare.",
                ["Yön.", "L", "d", "Kullanılabilir / toplam", "Kontrast 01", "Kontrast 02", "Homojenlik 01", "Homojenlik 02", "Fisher (kontrast)", "Fisher (homojenlik)"],
                [[q.method, q.L, q.d, f"{q.kullanilabilir} / {q.nesne}", f(q.kontrast_01, 2), f(q.kontrast_02, 2), f(q.homojenlik_01), f(q.homojenlik_02), f(q.fisher_kontrast), f(q.fisher_homojenlik)] for q in g.itertuples()], "kucuk")
r = []
cs = SEL[SEL.duzey == "cekirdek"].set_index(["method", "oznitelik"])
for o in YOGUNLUK + SEKIL + DOKU:
    h = [o]
    for y in "AB":
        if (y, o) in cs.index:
            q = cs.loc[(y, o)]
            h += [f"{f(q.ort0, 2)} ± {f(q.ss0, 2)}", f"{f(q.ort1, 2)} ± {f(q.ss1, 2)}", f(q.fisher), f(q.cohen_d, 2), int(q.fisher_sira), f"<b>{int(q.secim_sira)}</b>" if q.secim_sira <= 10 else "–"]
        else:
            h += ["sabit (0)", "sabit (0)", "NA", "NA", "–", "–"]
    r.append(h)
T["oz"] = tab(12, "Geliştirme kümesinde 24 özniteliğin sınıflara göre ayrışması (ort. ± ss, ddof = 1). Sıra: Fisher sırası. Seçim: Spearman elemesinden sonraki ilk 10.",
              ["Öznitelik"] + ["A: 01", "A: 02", "Fisher", "d", "Sıra", "Seçim", "B: 01", "B: 02", "Fisher", "d", "Sıra", "Seçim"], r, "minik")
r = []
for e in [f"D{i:02d}" for i in range(1, 17)]:
    for y in "AB":
        v, t = m.loc[(y, e, "val")], m.loc[(y, e, "test")]
        r.append([f"{y}-{e}", "Kare" if t.unit == "kare" else "Çekirdek", int(t.boyut), f"{int(v.n0)}/{int(v.n1)}", f(v.dengeli_dogruluk), f(v.f1),
                  f"{int(t.n0)}/{int(t.n1)}", f(t.dogruluk), f"<b>{f(t.dengeli_dogruluk)}</b>", f(t.f1)])
T["ana"] = tab(6, "32 ana deney. Boyut, kullanılan geçerli sütun sayısıdır. Sınıf 1 (02) pozitiftir. Kesinlik, duyarlılık ve karar oranı <code>metrics.csv</code> dosyasındadır; karar verilemeyen kare yoktur.",
               ["Deney", "Birim", "Boyut", "Doğr. n₀/n₁", "Doğr. dengeli", "Doğr. F1", "Test n₀/n₁", "Test doğruluk", "Test dengeli", "Test F1"], r, "minik")
r = []
for g in ("val", "test"):
    for y in "AB":
        a, b, c = (m.loc[(y, e, g)] for e in ("D06", "D07", "D15"))
        r.append([GR[g], y] + [f"{f(q.dengeli_dogruluk)} / {f(q.f1)}" for q in (a, b, c)] + [f((c.dengeli_dogruluk - a.dengeli_dogruluk) * 100, 1), f((b.dengeli_dogruluk - a.dengeli_dogruluk) * 100, 1)])
T["d15"] = tab(7, "D06, D07 ve D15: dengeli doğruluk / F1. Son iki sütun yüzde puan farkıdır.", ["Grup", "Yöntem", "D06", "D07", "D15", "D15 − D06", "D07 − D06"], r)
o = csv("sonuclar/kontrol_onisleme.csv")
oi = o.set_index(["method", "surum", "split"])
T["on"] = tab(9, "D07'ye ön işlemenin etkisi (dengeli doğruluk / F1). Maskeler ve nesneler sabittir.", ["Yöntem", "Grup", "n₀/n₁", "Ham", "Min–maks", "CLAHE", "Min–maks − ham (yp)", "CLAHE − ham (yp)"],
              [[y, GR[g], f"{int(oi.loc[(y, 'ham', g)].n0)}/{int(oi.loc[(y, 'ham', g)].n1)}"] + [f"{f(oi.loc[(y, v, g)].dengeli_dogruluk)} / {f(oi.loc[(y, v, g)].f1)}" for v in ("ham", "minmaks", "clahe")]
               + [f((oi.loc[(y, v, g)].dengeli_dogruluk - oi.loc[(y, "ham", g)].dengeli_dogruluk) * 100, 1) for v in ("minmaks", "clahe")] for y in "AB" for g in ("val", "test")])
k = csv("sonuclar/kontrol_sinir.csv")
i2 = k[k.A_cell.notna() & k.B_cell.notna()]
OL = ["alan", "cevre", "dairesellik", "ortalama", "kontrast", "entropi"]
T["sinir"] = tab(10, f"GT'ye göre ortalama mutlak fark; iki yöntemin de eşleştiği {len(i2)} nesne.", ["Ölçü", "GT ortalaması", "A farkı", "B farkı", "A'nın daha yakın olduğu oran"],
                 [[v, f(i2["gt_" + v].mean(), 2), f(i2[f"A_{v}_fark"].mean()), f(i2[f"B_{v}_fark"].mean()), f((i2[f"A_{v}_fark"] < i2[f"B_{v}_fark"]).mean(), 2)] for v in OL])
h = csv("sonuclar/hata_turleri.csv")
ht = h[h.split == "test"].groupby(["method", "sequence", "tur"]).size()
T["hata"] = tab(11, "Testte segmentasyon hata türleri (17 + 17 karedeki toplam).", ["Yöntem", "Sekans", "Kaçırılan", "Birleşmiş", "Parçalanmış", "Fazladan"],
                [[y, s] + [int(ht.get((y, s, t), 0)) for t in ("kacirilan", "birlesmis", "parcalanmis", "fazladan")] for y in "AB" for s in ("01", "02")])
g = csv("sonuclar/kontrol_gorsel.csv")
T["gorsel"] = tab(8, "Görsel tahmin ile D12 ve D16 kararları, aynı 10 doğrulama karesi. Parantez: n₀–n₁ oyları.", ["No", "Kare", "Gerçek", "Görsel", "A-D12", "B-D12", "A-D16", "B-D16"],
                  [[q["no"], f"{q.sequence}/t{q.frame:03d}", q.sequence, f"{int(q.tahmin):02d}"] + [f"{int(q[f'{y}_{e}']) + 1:02d} ({int(q[f'{y}_{e}_n0'])}–{int(q[f'{y}_{e}_n1'])})" for e in ("D12", "D16") for y in "AB"] for _, q in g.iterrows()], "kucuk")
b2, b2u, b3, b4 = (csv(f"sonuclar/bonus_{a}.csv") for a in ("b2", "b2_uyum", "b3", "b4"))
T["b2"] = tab("B2", "D07, tüm test nesneleri ve ortak GT çekirdekleri.", ["Küme", "Yöntem", "n₀/n₁", "Dengeli doğruluk", "F1"], [[{"tum": "Tüm nesneler", "ortak": "Ortak çekirdekler"}[q.kume], q.method, f"{q.n0}/{q.n1}", f(q.dengeli_dogruluk), f(q.f1)] for q in b2.itertuples()])
b3i = b3.set_index(["girdi", "split"])
T["b3"] = tab("B3", "Kare düzeyinde arka plan ve parlaklık girdileri (17 + 17 test, 16 + 16 doğrulama karesi).", ["Girdi", "Boyut", "Doğrulama dengeli", "Test dengeli", "Test F1"],
              [[a, int(b3i.loc[(a, "test")].boyut), f(b3i.loc[(a, "val")].dengeli_dogruluk), f(b3i.loc[(a, "test")].dengeli_dogruluk), f(b3i.loc[(a, "test")].f1)] for a in b3.girdi.unique()])
T["b4"] = tab("B4", "Sabit D07 tahminleri, TRA ile eşleşen test nesneleri.", ["Yöntem", "Küme", "n₀/n₁", "Dengeli doğruluk", "Duyarlılık (02)", "F1"], [[q.method, q.kume, f"{q.n0}/{q.n1}", f(q.dengeli_dogruluk), f(q.duyarlilik), f(q.f1)] for q in b4.itertuples()])

V = {}
for y in "AB":
    for e in range(1, 17):
        for g in ("val", "test"):
            V[f"{y}{e:02d}{g[0]}"] = f(m.loc[(y, f"D{e:02d}", g)].dengeli_dogruluk)
    q = P[(P.method == y) & (P.split == "test") & (P.sequence == "02") & (P.frame == 0)].set_index("experiment")
    for e in ("D12", "D16"):
        V[f"{y}{e}oy"] = f"{int(q.loc[e].n0)}–{int(q.loc[e].n1)}"
    V[y + "d0"], V[y + "d1"] = f(q.loc["D16"].mean_d0), f(q.loc["D16"].mean_d1)
    q = SG[(SG.method == y) & (SG.sequence == "02") & (SG.frame == 0)].iloc[0]
    V[y + "dice0"], V[y + "say0"], V["ref0"] = f(q.dice_ST), int(q["count"]), int(q.ref_count)
    V[y + "k16"] = int(m.loc[(y, "D16", "test")].g1t0)
B = json.loads((KOK / "sonuclar" / "secim_bilgisi.json").read_text(encoding="utf-8"))
for y in "AB":
    V[y + "ilk3"] = ", ".join(B[y]["secilen10"][:3]); V[y + "kare10"] = ", ".join(B[y]["kare_secilen10"]); V[y + "ilk10"] = ", ".join(B[y]["secilen10"])
V["ortak10"] = len(set(B["A"]["secilen10"]) & set(B["B"]["secilen10"]))
u = b2u.iloc[0]
V |= {f"u{a}": int(u[a]) for a in u.index}
SEKLER = dict(akis=("figures/akis.png", 78), egitim=("figures/egitim.png", 92), maskeler=("ozel/sekil/maskeler.png", 100), sayim=("figures/sayim.png", 92), dagilim=("figures/dagilim.png", 92),
              sacilim=("figures/sacilim.png", 88), korelasyon=("figures/korelasyon.png", 92), siralama=("figures/siralama.png", 92), deneyler=("figures/deneyler.png", 92), karisiklik=("figures/karisiklik.png", 92), hatalar=("ozel/sekil/hatalar.png", 90))


def main():
    import re
    s = (KOK / "araclar" / "rapor_metni.html").read_text(encoding="utf-8")
    n = [0]
    def sekil(a):
        n[0] += 1
        yol, w = SEKLER[a[1]]
        return sek(n[0], yol, a[2].strip(), w)
    s = re.sub(r"\{\{S:(\w+)\|(.*?)\}\}", sekil, s, flags=re.S)
    s = re.sub(r"\{\{T:(\w+)\}\}", lambda a: T[a[1]], s)
    s = re.sub(r"\{\{(\w+)\}\}", lambda a: str(V[a[1]]), s)
    assert "{{" not in s
    d = KOK / "rapor"; d.mkdir(exist_ok=True)
    (d / "Rapor.html").write_text(s, encoding="utf-8")
    pdf = d / "Rapor.pdf"; pdf.unlink(missing_ok=True)
    subprocess.run([EDGE, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf}", (d / "Rapor.html").as_uri()], check=True, timeout=90, capture_output=True)
    print(pdf.stat().st_size // 1024, "KB; sayfa:", len(re.findall(rb"/Type\s*/Page\b", pdf.read_bytes())))


if __name__ == "__main__":
    main()
