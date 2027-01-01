"""U-Net tahmin süresi (okuma hariç: normalizasyon + tahmin + eşik) ve kayıtlı maskelerin yeniden üretimi.
torch kurulu Python ile: python src/sure_unet.py  -> sonuclar/sure_unet.csv"""
import csv
import json
import os
import time

os.environ["PILOT"] = "0"
n = json.load(open("UNet_Starter.ipynb", encoding="utf-8"))
ns = {}
for c in n["cells"]:
    k = "".join(c["source"])
    if c["cell_type"] == "code":
        exec(compile(k, "defter", "exec"), ns)
        if "def predict" in k:
            break
torch, np, OUT = ns["torch"], ns["np"], ns["OUT"]
ns["model"].load_state_dict(torch.load(OUT / "best_model.pth", map_location=ns["device"], weights_only=True))
r, fark = [], 0
ks = ns["subset"]("val") + ns["subset"]("test")
ns["predict"](ns["read"](ns["files"](*ks[0])[0]))  # ısınma
for s, i in ks:
    x = ns["read"](ns["files"](s, i)[0])
    t = time.perf_counter()
    m, _ = ns["predict"](x)
    ms = (time.perf_counter() - t) * 1000
    fark += int((m != (ns["read"](OUT / "binary" / s / f"t{i:03}.png") > 0)).sum())
    r.append(dict(sequence=s, frame=i, maske_ms=round(ms, 2)))
with open("sonuclar/sure_unet.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, r[0], quoting=csv.QUOTE_NONNUMERIC); w.writeheader(); w.writerows(r)
print("kare", len(r), "farklı piksel", fark, "ort ms", np.mean([q["maske_ms"] for q in r]).round(1), ns["device"], torch.get_num_threads(), "iş parçacığı")
