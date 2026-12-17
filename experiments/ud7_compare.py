"""UD7 Hito 3: comparación reproducible y evidencia de errores reales.

Ejecutar desde la raíz DESPUÉS de obtener los splits corregidos de UD6 y
entrenar CNN, Fine-Tuning y LoRA sobre esos mismos splits.
No ajusta umbrales ni hiperparámetros usando test.
"""
import json
import sys
import hashlib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

CORE = ("CNN propia", "Fine-Tuning", "LoRA")
CLASSES = ("normal", "neumonia")


def metrics(y, probs):
    """Métricas binarias verificadas directamente sobre etiquetas de test."""
    y = np.asarray(y).reshape(-1)
    probs = np.asarray(probs)
    if probs.shape != (len(y), 2) or not len(y) or not np.isfinite(probs).all():
        raise ValueError("Probabilidades inválidas")
    if not np.all((probs >= 0) & (probs <= 1)) or not np.allclose(probs.sum(1), 1, atol=1e-4):
        raise ValueError("Probabilidades fuera de rango o sin normalizar")
    if set(y.tolist()) != {0, 1}:
        raise ValueError("El test debe contener ambas clases")
    pred = probs.argmax(axis=1)
    tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    tp = int(((y == 1) & (pred == 1)).sum())
    def safe(a, b): return a / b if b else 0.0
    f1p = safe(2*tp, 2*tp+fp+fn)
    f1n = safe(2*tn, 2*tn+fp+fn)
    return {"tn":tn,"fp":fp,"fn":fn,"tp":tp,
            "test_acc":safe(tn+tp,len(y)),
            "test_macro_f1":(f1p+f1n)/2,
            "test_recall_neumonia":safe(tp,tp+fn),
            "test_recall_normal":safe(tn,tn+fp),
            "test_precision_neumonia":safe(tp,tp+fp),
            "fpr":safe(fp,fp+tn),"fnr":safe(fn,fn+tp)}, pred


def select_cases(predictions, n=3):
    """Prioridad: un FN y un FP cuando existan; LoRA, FT, CNN; índices distintos."""
    errors = predictions[predictions["tipo"].isin(["FN","FP"]) & predictions["modelo_corto"].isin(CORE)].copy()
    priority = {"LoRA":0,"Fine-Tuning":1,"CNN propia":2}
    errors["_priority"] = errors["modelo_corto"].map(priority)
    errors = errors.sort_values(["_priority","confianza","indice_test"],ascending=[True,False,True])
    selected, used = [], set()
    def add(row):
        selected.append(row)
        used.add(int(row["indice_test"]))
    for typ in ("FN", "FP"):
        if len(selected) >= n: break
        subset = errors[(errors.tipo == typ) & ~errors.indice_test.isin(used)]
        if not subset.empty: add(subset.iloc[0])
    for _, row in errors.iterrows():
        if len(selected) >= n: break
        if int(row.indice_test) not in used: add(row)
    cols = [c for c in predictions.columns if c != "_priority"]
    return pd.DataFrame(selected, columns=cols).reset_index(drop=True)


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def main():
    import torch
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from backend.services.common import project_root, get_device, load_pneumonia, dataset_fingerprint, audit_image_splits
    from backend.services import ud6_cnn as cnn, ud7_transfer_lora as vit
    root=project_root()
    exp=root/"experiments"
    fp=dataset_fingerprint("UD7")
    data=load_pneumonia()
    audit=audit_image_splits(data)
    if any(audit[k] for k in ("train_val","train_test","val_test")):
        raise RuntimeError("Fuga de imágenes: coordine la corrección con UD6")
    device=get_device()
    X,yt=data["test"]
    y=yt.numpy().reshape(-1)
    manifest=json.loads((root/"models/manifest_models.json").read_text(encoding="utf-8"))
    entries={x["nombre"]:x for x in manifest["checkpoints"]}
    csvs={"CNN propia":pd.read_csv(exp/"ud6_resultados.csv"),
          "transfer":pd.read_csv(exp/"ud7_resultados.csv")}
    specs=[
        ("CNN propia","ud6_cnn",None,cnn.MODEL_NAME),
        ("Fine-Tuning","ud7_full_ft","full_ft",vit.MODE_NAMES["full_ft"]),
        ("LoRA","ud7_lora","lora",vit.MODE_NAMES["lora"])]
    if "ud7_linear_probe" in entries and entries["ud7_linear_probe"].get("dataset_sha256")==fp:
        specs.append(("Linear Probe","ud7_linear_probe","linear_probe",vit.MODE_NAMES["linear_probe"]))
    results, details, loaded = [], [], {}
    for short, checkpoint, mode, model_name in specs:
        entry=entries.get(checkpoint,{})
        if entry.get("dataset_sha256")!=fp:
            raise RuntimeError(f"{checkpoint}: faltan pesos trazables al mismo split H3. Entrene el modelo correspondiente.")
        path=root/entry["ruta"]
        if not path.is_file(): raise FileNotFoundError(path)
        source=csvs["CNN propia"] if mode is None else csvs["transfer"]
        row=source[source.modelo==model_name]
        if len(row)!=1: raise ValueError(f"Resumen de entrenamiento no único: {model_name}")
        row=row.iloc[0]
        if "dataset_sha256" in row and row["dataset_sha256"]!=fp:
            raise ValueError(f"Resumen de entrenamiento de otro dataset: {model_name}")
        if mode is None:
            model=cnn.load_service_model(device=device)
            probs=cnn.predict_proba(model,X,device)
        else:
            model,ck=vit.load_service_model(mode,device=device)
            probs=vit.predict_proba(model,X,device)
        loaded[short]=(model,mode,probs)
        m,pred=metrics(y,probs)
        # Tiempo y parámetros provienen de la corrida real registrada; verificar que
        # el resumen coincide con las métricas de los pesos reabiertos.
        if not np.isclose(float(row["test_macro_f1"]),m["test_macro_f1"],atol=.001):
            raise RuntimeError(f"CSV y checkpoint difieren en F1: {model_name}. Revise la corrida antes de publicar.")
        total=sum(p.numel() for p in model.parameters())
        trainable=int(row["params_entrenables"])
        actual_trainable=sum(p.numel() for p in model.parameters() if p.requires_grad)
        if trainable!=actual_trainable or not np.isclose(float(row["pct_params_entrenables"]),100*trainable/total,atol=.02):
            raise RuntimeError(f"Conteo de parámetros inconsistente: {model_name}")
        result={"modelo":model_name,"modelo_corto":short,"params_totales":total,
                "params_entrenables":trainable,"pct_params_entrenables":100*trainable/total,
                "t_epoca_s":float(row["t_epoca_s"]),"t_total_s":float(row["t_total_s"]),
                "dataset_sha256":fp,"checkpoint_sha256":digest(path),**m}
        results.append(result)
        for i,(a,b,p) in enumerate(zip(y,pred,probs)):
            tipo="VP" if a==b==1 else "VN" if a==b==0 else "FN" if a==1 else "FP"
            details.append({"modelo_corto":short,"modelo":model_name,"indice_test":i,
                            "real":CLASSES[int(a)],"prediccion":CLASSES[int(b)],"tipo":tipo,
                            "p_neumonia":float(p[1]),"confianza":float(p[b])})
    table=pd.DataFrame(results)
    preds=pd.DataFrame(details)
    failures=preds[preds.tipo.isin(["FP","FN"])].copy()
    selected=select_cases(preds)
    table.to_csv(exp/"ud7_comparacion_final.csv",index=False)
    preds.to_csv(exp/"ud7_predicciones_test.csv",index=False)
    failures.to_csv(exp/"ud7_fallos_test.csv",index=False)
    selected.to_csv(exp/"ud7_fallos_seleccionados.csv",index=False)
    plot=exp/"ud7_fallos_gradcam.png"
    plot.unlink(missing_ok=True)
    if len(selected):
        fig, axes=plt.subplots(len(selected),4,figsize=(12,3.1*len(selected)),squeeze=False)
        for r,case in selected.iterrows():
            i=int(case.indice_test)
            x=X[i:i+1]
            image=x[0,0].cpu().numpy()
            axes[r,0].imshow(image,cmap="gray",vmin=0,vmax=1)
            axes[r,0].set_title(f"Test #{i} · real: {case.real}\n{case.modelo_corto}: {case.tipo}")
            for c,short in enumerate(CORE,1):
                model,mode,probs=loaded[short]
                k=int(probs[i].argmax())
                if mode is None:
                    cam,_=cnn.gradcam(model,x.to(device),class_idx=k)
                else:
                    cam=vit.gradcam_vit(model,vit.prep(x,device),class_idx=k)
                if not np.isfinite(cam).all():
                    raise ValueError(f"Grad-CAM inválido: {short}, índice {i}")
                ax=axes[r,c]
                ax.imshow(image,cmap="gray",vmin=0,vmax=1)
                ax.imshow(cam,cmap="jet",alpha=.42,vmin=0,vmax=1)
                ax.set_title(f"{short}: {CLASSES[k]}\nP(neumonía)={probs[i,1]:.3f}",fontsize=10)
            for ax in axes[r]:ax.axis("off")
        fig.tight_layout()
        fig.savefig(plot,dpi=180,bbox_inches="tight")
        plt.close(fig)
    lines=["# UD7 · Análisis de errores reales en test","",
           f"Dataset SHA-256: `{fp}`. Total: {len(y)} imágenes de prueba.",
           "Se usó argmax (sin reajustar el umbral con test). Los tiempos proceden de los entrenamientos registrados.",
           "", "## Comparación de fallos","",
           "| Modelo | FP | FN | Sensibilidad | Especificidad | Macro-F1 |",
           "|---|---:|---:|---:|---:|---:|"]
    for _,r in table.iterrows():
        lines.append(f"| {r.modelo_corto} | {r.fp} | {r.fn} | {r.test_recall_neumonia:.4f} | {r.test_recall_normal:.4f} | {r.test_macro_f1:.4f} |")
    lines+=["","## Casos seleccionados",""]
    for j,r in selected.iterrows():
        explanation=("Falso negativo: una imagen positiva se clasificó como normal." if r.tipo=="FN" else
                     "Falso positivo: una imagen normal se clasificó como neumonía.")
        lines.append(f"{j+1}. Test #{int(r.indice_test)}, {r.modelo_corto}: real {r.real}, predicción {r.prediccion}; P(neumonía)={r.p_neumonia:.4f}. {explanation}")
    if len(selected)<3:
        lines.append(f"Solo se encontraron {len(selected)} imágenes de error distintas bajo el criterio; no se inventaron casos.")
    lines+=["","Grad-CAM muestra regiones relacionadas con la predicción, no prueba causalidad ni validez clínica. El equipo debe inspeccionar el PNG y describir los mapas observados sin atribuir hallazgos radiológicos no verificados.",
            "Prototipo académico, no diagnóstico médico."]
    (exp/"ud7_analisis_fallos.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(table[["modelo_corto","test_macro_f1","test_recall_neumonia","test_recall_normal","fp","fn","t_epoca_s","pct_params_entrenables"]].to_string(index=False))
    print(f"Casos reales seleccionados: {len(selected)}. Consulte experiments/ud7_analisis_fallos.md.")

if __name__=="__main__":
    main()
