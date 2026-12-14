"""experiments/ud10_demo_pipeline.py - Prueba del orquestador RNAPBackendService (UD10) sobre escenarios emparejados.

Como la imagen (PneumoniaMNIST) y el ECG (MIT-BIH) vienen de datasets distintos, se arman pares de prueba
SOLO con datos de TEST, en 4 tipos de escenario (10 pares cada uno, SEED = 42):

    imagen normal   + latido normal      -> se espera riesgo bajo
    imagen normal   + latido arritmico
    imagen neumonia + latido normal
    imagen neumonia + latido arritmico   -> se espera riesgo alto

Salidas en experiments/: ud10_escenarios_fusion.csv, ud10_resumen_fusion.csv y ud10_ejemplo_dto.json

Uso (desde la raiz del proyecto):  python experiments/ud10_demo_pipeline.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from backend.services.common import SEED, load_pneumonia  # noqa: E402
from backend.services.pipeline import RNAPBackendService  # noqa: E402

N_POR_ESCENARIO = 10
ECG_NPZ = ROOT / "data" / "ecg" / "mitbih_beats_187.npz"


def main():
    rng = np.random.RandomState(SEED)
    svc = RNAPBackendService()
    Xte, yte = load_pneumonia()["test"]
    imgs = {k: rng.choice(np.where(yte.numpy() == k)[0], N_POR_ESCENARIO * 2, replace=False) for k in (0, 1)}

    if ECG_NPZ.exists():
        d = np.load(ECG_NPZ)
        xb, yb = d["x_test"], d["y_test"]          # latidos crudos en mV; el scaler va dentro del servicio UD9
        beats = {0: rng.choice(np.where(yb == 0)[0], N_POR_ESCENARIO * 2, replace=False),
                 1: rng.choice(np.where(yb != 0)[0], N_POR_ESCENARIO * 2, replace=False)}
    else:
        print(f"AVISO: no existe {ECG_NPZ.relative_to(ROOT)} (lo genera get_data.py). Se prueba solo la rama visual.")
        xb = yb = beats = None

    filas, ejemplo = [], None
    for img_c in (0, 1):
        for ecg_c in (0, 1):
            for i in range(N_POR_ESCENARIO):
                ii = imgs[img_c][i + N_POR_ESCENARIO * ecg_c]
                image = Xte[ii, 0].numpy()
                beat = xb[beats[ecg_c][i + N_POR_ESCENARIO * img_c]] if beats else None
                dto = svc.predict_multimodal(image=image, beat=beat)
                f = dto["fusion_tardia"]
                filas.append({
                    "escenario": f"img_{'neumonia' if img_c else 'normal'}"
                                 + (f"+ecg_{'arritmia' if ecg_c else 'normal'}" if beats else "+sin_ecg"),
                    "img_real": img_c, "ecg_real": ecg_c if beats else None,
                    "riesgo_real": int(img_c or (ecg_c if beats else 0)),
                    "prob_neumonia_ud7": dto["vision"]["ud7_transfer_lora"].get("prob_neumonia"),
                    "imagen_atipica_ud8": f["imagen_atipica"],
                    "riesgo_secuencial_ud9": f["riesgo_secuencial"],
                    "score_triaje": f["score_triaje"], "nivel": f["nivel"], "latencia_ms": dto["latencia_ms"],
                })
                if ejemplo is None or (img_c == 1 and ecg_c == 1 and i == 0):
                    ejemplo = dto
            if not beats:
                break   # sin ECG, los escenarios de ECG no aplican

    df = pd.DataFrame(filas)
    out = ROOT / "experiments"
    df.to_csv(out / "ud10_escenarios_fusion.csv", index=False)
    resumen = df.groupby("escenario").agg(n=("score_triaje", "size"), score_medio=("score_triaje", "mean"),
                                          pct_alto=("nivel", lambda s: 100 * (s == "alto").mean()),
                                          pct_bajo=("nivel", lambda s: 100 * (s == "bajo").mean())).round(3)
    resumen.to_csv(out / "ud10_resumen_fusion.csv")
    (out / "ud10_ejemplo_dto.json").write_text(json.dumps(ejemplo, indent=2, ensure_ascii=False), encoding="utf-8")

    print(resumen.to_string())
    if df["riesgo_real"].nunique() == 2:
        print(f"\nAUC del score de triaje para separar casos con y sin riesgo: "
              f"{roc_auc_score(df['riesgo_real'], df['score_triaje']):.3f}")
    print("\nEjemplo de DTO que recibe la Capa 3:")
    print(json.dumps(ejemplo, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
