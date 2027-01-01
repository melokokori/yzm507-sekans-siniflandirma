# Hücre çekirdeklerinden görüntü sekansını belirleme

YZM507 Sayısal Görüntü İşleme, final projesi. Melih Turgut (244309019).

Vizedeki klasik segmentasyon (A) ve sıfırdan eğitilen U-Net (B) aynı karelerde çalıştırılır. Maskelerden çıkarılan
24 öznitelikle, çekirdeğin veya karenin hangi sekanstan (01/02) geldiği tahmin edilir.

| Test (34 kare) | A (klasik) | B (U-Net) |
|---|---|---|
| Dice (ST referansı) | 0,901 | 0,940 |
| Sayım MAE (TRA) | 1,24 | 1,44 |
| **D15, çekirdek dengeli doğruluk (birincil)** | **0,566** | **0,572** |
| D12, kare dengeli doğruluk | 1,000 | 1,000 |
| D16, kare dengeli doğruluk | 0,706 | 0,853 |

Test izlerinin çoğu geliştirmede de bulunur; sonuçlar yeni kayıtlara genellenemez.

## Veri
Cell Tracking Challenge, Fluo-N2DH-GOWT1 eğitim arşivi:
https://data.celltrackingchallenge.net/training-datasets/Fluo-N2DH-GOWT1.zip
Arşiv `veri/` altına açılır (`veri/Fluo-N2DH-GOWT1/01/t000.tif`). Ham görüntüler, maskeler ve bunları içeren şekiller depoda yoktur.

## Ortam
Python 3.14, `pip install -r requirements.txt`. Seed 11045 (09019 + 2026). U-Net CPU'da eğitildi (PyTorch 2.14.0, 6 iş parçacığı, 1.469 s).

## Çalıştırma sırası
1. `UNet_Starter.ipynb` (PILOT=False) → `final/11045/` (ağırlıklar, `training.csv`, ikili maskeler)
2. `main.ipynb` → bölünme, temizlik, öznitelikler, D01–D16, ölçütler, kontroller, bonuslar, şekiller
3. İsteğe bağlı: `python src/sure_unet.py` (U-Net süresi), `python araclar/rapor_olustur.py` (PDF, Windows + Edge)

`src/gorsel_tahmin.py` görsel tahmin sayfalarını üretir; tahminler sınıflandırma sonuçlarından önce kaydedilmiştir.

## Kilit
Test tahminleri `ed7e35b` commit'inde, ölçütler sonraki `e7615d5` commit'indedir. `main.ipynb`, yeniden üretilen `predictions.csv` dosyasının kilitli dosyayla aynı olduğunu denetler.

## Dosyalar
| Dosya | İçerik |
|---|---|
| `config.json`, `split.csv` | ayarlar; kare grupları, tampon ve anotasyon envanteri |
| `training.csv`, `segmentation.csv` | epoch kaydı; kare bazlı maske, sayım ve süre |
| `cells.csv`, `frames.csv`, `selection.csv` | çekirdek öznitelikleri; 72 kare özniteliği; istatistik ve seçim |
| `predictions.csv`, `metrics.csv` | uzaklık, oy ve gerekçeleriyle tahminler; 64 satır ölçüt (A/B × D01–D16 × doğrulama/test) |
| `sonuclar/` | temizlik, GLCM, kontrol, hata türü ve bonus tabloları |
| `figures/` | veri görüntüsü içermeyen grafikler |

`best_model.pth` özel teslim paketindedir.
