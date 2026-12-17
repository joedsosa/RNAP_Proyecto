"""experiments/ud10_consolidar.py - UD10 (integracion). Equipo 3.

Junta en un solo lugar lo que cada unidad dejo en experiments/ y models/:
- agrega a experiments/ablation_summary.csv las filas del estudio de aumentacion con CVAE (UD8, Andy);
- registra en models/manifest_models.json los checkpoints de UD9 que falten (con sus metricas de test);
- ordena la tabla por unidad y la imprime.

No entrena nada: solo lee resultados ya guardados. Se puede correr las veces que haga falta.
Uso (desde la raiz del proyecto):  python experiments/ud10_consolidar.py
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.services.common import ABLATION_COLS, register_checkpoint, upsert_ablation  # noqa: E402

EXP = ROOT / "experiments"
ORDEN = ["UD6_Vision", "UD7_Transfer", "UD7_PEFT", "UD8_Latente", "UD8_Aumentacion", "UD9_Secuencias"]


def filas_aumentacion_ud8():
    path = EXP / "ud8_augmentation" / "resultados.csv"
    if not path.exists():
        print("[UD8] no hay ud8_augmentation/resultados.csv; se omite")
        return
    df = pd.read_csv(path)
    rows = []
    for _, r in df.iterrows():
        sint = int(r["imagenes_sinteticas"])
        nombre = f"CNN_con_CVAE_{sint}_sinteticas" if sint else "CNN_sin_CVAE"
        rows.append(["UD8_Aumentacion", nombre, int(r["params_entrenables"]), float(r["pct_params_entrenables"]),
                     float(r["t_total_s"]), "Macro_F1_Test", round(float(r["test_macro_f1"]), 4)])
    upsert_ablation(rows, ["UD8_Aumentacion"])
    print(f"[UD8] {len(rows)} filas de aumentacion con CVAE agregadas")


def registrar_ud9():
    manifest = json.loads((ROOT / "models" / "manifest_models.json").read_text(encoding="utf-8"))
    ya = {c["nombre"] for c in manifest.get("checkpoints", [])}
    res_path = EXP / "ud9_resultados.csv"
    res = pd.read_csv(res_path).set_index("modelo") if res_path.exists() else None
    for arch in ["RNN", "LSTM", "GRU"]:
        nombre, ruta = f"ud9_{arch.lower()}", f"models/ud9_{arch.lower()}.pt"
        if nombre in ya or not (ROOT / ruta).exists():
            continue
        met = {}
        if res is not None and arch in res.index:
            met = {"macro_f1": float(res.loc[arch, "test_macro_f1"]), "accuracy": float(res.loc[arch, "test_acc"])}
        register_checkpoint(nombre, ruta, "UD9", f"{arch} de 2 capas (64 unidades) sobre latidos ECG de 187 muestras", met)
        print(f"[UD9] {nombre} registrado en el manifest")


def ordenar_tabla():
    path = EXP / "ablation_summary.csv"
    df = pd.read_csv(path)[ABLATION_COLS]
    df["_o"] = df["Unidad"].map({u: i for i, u in enumerate(ORDEN)}).fillna(len(ORDEN))
    df = df.sort_values(["_o"], kind="stable").drop(columns="_o")
    df.to_csv(path, index=False)
    return df


if __name__ == "__main__":
    filas_aumentacion_ud8()
    registrar_ud9()
    print(ordenar_tabla().to_string(index=False))
