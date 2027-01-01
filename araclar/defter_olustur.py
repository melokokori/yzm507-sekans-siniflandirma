"""main.ipynb'yi üretir (çıktısız)."""
from pathlib import Path

import nbformat as nbf

M, C = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
nb = nbf.v4.new_notebook()
nb.cells = [
    M("# Hücre çekirdeklerinden sekans belirleme: klasik yöntem (A) ve U-Net (B)\nYZM507 final projesi. Seed 11045. Kod `src/` altındadır; bu defter adımları yönergedeki sırayla çalıştırır.\n\n"
      "**Önce:** veri `veri/Fluo-N2DH-GOWT1/` altında olmalı ve `UNet_Starter.ipynb` (PILOT=False) çalıştırılmış olmalıdır; B maskeleri `final/11045/binary/` klasöründen okunur."),
    C("import hashlib, pathlib, subprocess, sys\nKOK = pathlib.Path.cwd()\n"
      "def calistir(*a):\n    r = subprocess.run([sys.executable, '-X', 'utf8', '-m', *a], capture_output=True, text=True, encoding='utf-8')\n    print(r.stdout[-6000:])\n    assert r.returncode == 0, r.stderr[-2000:]\n"
      "def ozet(ad): return hashlib.sha256((KOK / ad).read_bytes()).hexdigest()\n"
      "assert (KOK / 'veri' / 'Fluo-N2DH-GOWT1').is_dir(), 'Veri yok: README'\nassert (KOK / 'final' / '11045' / 'binary').is_dir(), 'Önce UNet_Starter.ipynb'\nkilit = ozet('predictions.csv')"),
    M("## 1. Bölünme ve iz kesişimleri"), C("calistir('src.bolunme')"),
    M("## 2. Maske temizliği (yalnız doğrulama) ve GLCM ayar deneyi (yalnız geliştirme)"),
    C("calistir('src.temizlik_secimi', 'A')\ncalistir('src.temizlik_secimi', 'B')\ncalistir('src.glcm_deneyi')"),
    M("## 3. Çekirdek tabloları"), C("for y in 'AB':\n    calistir('src.nesneler', y, 'train', 'val', 'test')"),
    M("## 4. D01–D16 tahminleri\nKayıtlı (kilitli) `predictions.csv` ile birebir aynı çıkmalıdır."),
    C("calistir('src.tahmin')\nassert ozet('predictions.csv') == kilit, 'Tahminler kilitten farklı'\nprint('Tahminler kilitli dosyayla aynı')"),
    M("## 5. Ölçütler, segmentasyon ve kontroller"),
    C("calistir('src.olcut')\ncalistir('src.segment_olc')\ncalistir('src.sure')\nfor k in ('onisleme', 'sinir', 'gorsel'):\n    calistir('src.kontrol', k)\ncalistir('src.hata_turleri')"),
    M("## 6. Bonus B2–B4 ve şekiller"), C("for b in ('b2', 'b3', 'b4'):\n    calistir('src.bonus', b)\ncalistir('src.sekiller')"),
]
nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}
nbf.write(nb, Path(__file__).resolve().parent.parent / "main.ipynb")
