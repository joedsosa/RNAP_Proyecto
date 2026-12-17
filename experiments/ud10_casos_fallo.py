"""experiments/ud10_casos_fallo.py - UD10. Tres casos REALES de fallo del sistema completo (datos de TEST).

Todos los casos pasan por el orquestador RNAPBackendService, igual que en la app:

  1. Visual: radiografia NORMAL que el sistema marca como neumonia (falso positivo con Grad-CAM del ViT).
     Se usa el caso test #103 que UD7 ya habia detectado como su falso positivo mas seguro.
  2. Secuencial: latido S (supraventricular) que la GRU clasifica como N con alta confianza.
  3. Fusion: neumonia que los modelos visuales detectan con certeza, pero con ECG normal la regla 0.6/0.4
     deja el nivel en "medio" en lugar de "alto".

Salidas en experiments/: ud10_casos_fallo.png y ud10_casos_fallo.csv
Uso (desde la raiz del proyecto):  python experiments/ud10_casos_fallo.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from backend.services.common import load_pneumonia  # noqa: E402
from backend.services.pipeline import RNAPBackendService  # noqa: E402
from backend.services.ud9_sequences import load_checkpoint  # noqa: E402

EXP = ROOT / "experiments"
IDX_FP_VISUAL = 103          # falso positivo mas seguro de UD7 (experiments/ud7_fallos_seleccionados.csv)


def resumen_vision(dto):
    v = dto["vision"]
    return (f"UD6 P(neu)={v['ud6_cnn'].get('prob_neumonia')} | UD7 P(neu)={v['ud7_transfer_lora'].get('prob_neumonia')}"
            f" | UD8 atipica={v['ud8_latente'].get('es_atipica')}")


@torch.no_grad()
def peor_latido_s(xb, yb):
    """Latido S de test que la GRU clasifica como N con la mayor confianza."""
    model, ck = load_checkpoint("GRU")
    idx = np.where(yb == ck["classes"].index("S"))[0]
    x = (xb[idx] - ck["scaler"]["mean"]) / ck["scaler"]["std"]
    probs = torch.cat([torch.softmax(model(torch.tensor(x[i:i + 1024], dtype=torch.float32).unsqueeze(-1)), 1)
                       for i in range(0, len(x), 1024)]).numpy()
    pred = probs.argmax(1)
    n_idx = ck["classes"].index("N")
    perdidos = np.where(pred == n_idx)[0]
    j = perdidos[np.argmax(probs[perdidos, n_idx])]
    return int(idx[j]), len(perdidos), len(idx)


def main():
    svc = RNAPBackendService()
    Xte, yte = load_pneumonia()["test"]
    d = np.load(ROOT / "data" / "ecg" / "mitbih_beats_187.npz")
    xb, yb = d["x_test"], d["y_test"]
    n_beats = np.where(yb == 0)[0]
    filas = []

    # ---- caso 1: falso positivo visual
    img1 = Xte[IDX_FP_VISUAL, 0].numpy()
    beat_n = xb[n_beats[0]]
    dto1 = svc.predict_multimodal(image=img1, beat=beat_n, gradcam=True)
    cam = dto1["vision"]["ud7_transfer_lora"].pop("gradcam", None)
    filas.append({"caso": 1, "tipo": "visual (falso positivo)", "indice_test": IDX_FP_VISUAL, "real": "normal + latido N",
                  "detalle": resumen_vision(dto1), "score": dto1["fusion_tardia"]["score_triaje"],
                  "nivel": dto1["fusion_tardia"]["nivel"], "nivel_esperado": "bajo"})

    # ---- caso 2: latido S perdido por la GRU
    j, n_perdidos, n_s = peor_latido_s(xb, yb)
    img_normal = None                       # radiografia normal que el sistema SI clasifica bien
    for i in np.where(yte.numpy() == 0)[0][:60]:
        r = svc.predict_image(Xte[int(i), 0].numpy())
        if r["riesgo_visual"] is not None and r["riesgo_visual"] < 0.05:
            img_normal = int(i)
            break
    dto2 = svc.predict_multimodal(image=Xte[img_normal, 0].numpy(), beat=xb[j])
    s = dto2["secuencia"]
    filas.append({"caso": 2, "tipo": "secuencial (S clasificado como N)", "indice_test": j, "real": "normal + latido S",
                  "detalle": f"GRU: {s.get('clase_pred')} {s.get('probabilidades')} | {n_perdidos} de {n_s} latidos S de test se clasifican como N",
                  "score": dto2["fusion_tardia"]["score_triaje"], "nivel": dto2["fusion_tardia"]["nivel"],
                  "nivel_esperado": "medio o alto"})

    # ---- caso 3: neumonia segura diluida por la regla de fusion
    neu = np.where(yte.numpy() == 1)[0]
    best = None
    for i in neu[:60]:
        r = svc.predict_image(Xte[int(i), 0].numpy())
        if r["riesgo_visual"] is not None and r["riesgo_visual"] >= 0.999:
            best = int(i)
            break
    dto3 = svc.predict_multimodal(image=Xte[best, 0].numpy(), beat=beat_n)
    filas.append({"caso": 3, "tipo": "fusion (neumonia segura queda en medio)", "indice_test": best,
                  "real": "neumonia + latido N", "detalle": resumen_vision(dto3),
                  "score": dto3["fusion_tardia"]["score_triaje"], "nivel": dto3["fusion_tardia"]["nivel"],
                  "nivel_esperado": "alto"})

    pd.DataFrame(filas).to_csv(EXP / "ud10_casos_fallo.csv", index=False)

    # ---- figura
    fig = plt.figure(figsize=(13, 8.2), dpi=150)
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1])
    a = fig.add_subplot(gs[0, 0]); a.imshow(img1, cmap="gray"); a.axis("off")
    a.set_title(f"Caso 1 · test #{IDX_FP_VISUAL}\nreal: NORMAL", fontsize=10)
    a = fig.add_subplot(gs[0, 1]); a.imshow(img1, cmap="gray")
    if cam is not None:
        a.imshow(np.asarray(cam), cmap="jet", alpha=0.45)
    a.axis("off")
    v = dto1["vision"]
    a.set_title(f"Grad-CAM ViT+LoRA\nUD6 {v['ud6_cnn'].get('prob_neumonia')} · UD7 {v['ud7_transfer_lora'].get('prob_neumonia')}"
                f" → {dto1['fusion_tardia']['nivel'].upper()}", fontsize=10)

    a = fig.add_subplot(gs[0, 2:])
    t = np.arange(xb.shape[1])
    m, sd = xb[n_beats].mean(0), xb[n_beats].std(0)
    a.fill_between(t, m - sd, m + sd, color="#94a3b8", alpha=0.35, label="latidos N de test (media ± 1 DE)")
    a.plot(t, m, color="#475569", lw=1.2)
    a.plot(t, xb[j], color="#dc2626", lw=1.8, label=f"latido S #{j} (predicho N)")
    a.set_title(f"Caso 2 · GRU: S → {s.get('clase_pred')} (P(N)={s.get('probabilidades', {}).get('N')})"
                f" → nivel {dto2['fusion_tardia']['nivel'].upper()}", fontsize=10)
    a.set_xlabel("muestra (360 Hz)"); a.set_ylabel("mV"); a.legend(fontsize=8, loc="upper right")
    a.spines[["top", "right"]].set_visible(False)

    a = fig.add_subplot(gs[1, 0]); a.imshow(Xte[best, 0].numpy(), cmap="gray"); a.axis("off")
    a.set_title(f"Caso 3 · test #{best}\nreal: NEUMONÍA", fontsize=10)
    a = fig.add_subplot(gs[1, 1:3])
    f3 = dto3["fusion_tardia"]
    comp = [0.6 * f3["riesgo_visual"], 0.4 * f3["riesgo_secuencial"]]
    a.barh(["0.6 × riesgo visual", "0.4 × riesgo ECG"], comp, color=["#1d4ed8", "#16a34a"])
    a.axvline(0.40, color="#b45309", ls="--", lw=1); a.axvline(0.70, color="#b91c1c", ls="--", lw=1)
    a.text(0.405, 1.45, "medio", color="#b45309", fontsize=8); a.text(0.705, 1.45, "alto", color="#b91c1c", fontsize=8)
    a.set_xlim(0, 1); a.set_title(f"score = {f3['score_triaje']} → {f3['nivel'].upper()} (se esperaba ALTO)", fontsize=10)
    a.spines[["top", "right"]].set_visible(False)
    a = fig.add_subplot(gs[1, 3]); a.axis("off")
    a.text(0, 0.5, "Con P(neumonía) = 1.0\ny ECG normal, el score\nmáximo posible es 0.6:\nla regla nunca llega\na ALTO.",
           fontsize=9, va="center")
    fig.suptitle("Tres casos reales de fallo del sistema (conjunto de prueba)", fontsize=12, weight="bold")
    plt.tight_layout()
    fig.savefig(EXP / "ud10_casos_fallo.png", facecolor="white")
    print(pd.DataFrame(filas).to_string(index=False))


if __name__ == "__main__":
    main()
