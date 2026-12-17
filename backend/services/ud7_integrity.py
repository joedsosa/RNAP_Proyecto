import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from backend.services import common

SPLITS = ("train", "val", "test")
METHOD = "ud7-tensor-splits-sha256-v1"

# auditoria anti-leakage
def clean_splits(data):
    out, seen, removed = {}, set(), {}
    for s in ("test","val","train"):
        X,y=data[s]
        X=torch.as_tensor(X).detach().cpu().contiguous().float()
        y=torch.as_tensor(y).detach().cpu().reshape(-1).long()
        if X.ndim!=4 or tuple(X.shape[1:])!=(1,64,64) or len(X)!=len(y):
            raise ValueError(f"Formato visual no compatible en {s}: {tuple(X.shape)}")
        if not torch.isfinite(X).all() or X.min()<0 or X.max()>1:
            raise ValueError(f"Se esperan imágenes normalizadas [0,1] en {s}")
        pixels=(X.numpy()*255).round().astype(np.uint8)
        hashes=[hashlib.sha256(a.tobytes()).digest() for a in pixels]
        keep=torch.tensor([h not in seen for h in hashes],dtype=torch.bool)
        out[s]=(X[keep],y[keep]); removed[s]=int((~keep).sum())
        seen.update(h for h,k in zip(hashes,keep.tolist()) if k)
        if set(out[s][1].tolist())!={0,1}:
            raise ValueError(f"Falta una clase en {s} después de depurar")
    report=audit_image_splits(out)
    report["removidas_entre_splits"]=removed
    report["alcance"]="UD7 en memoria; no se modifican los NPZ de UD6"
    return {s:out[s] for s in SPLITS},report

# auditoria anti-leakage
def audit_image_splits(data):
    h={s:{hashlib.sha256(a.tobytes()).digest() for a in
         (data[s][0].detach().cpu().numpy()*255).round().astype(np.uint8)} for s in SPLITS}
    return {**{f"{a}_{b}":len(h[a]&h[b]) for a,b in
               (("train","val"),("train","test"),("val","test"))},
            "n":{s:len(data[s][1]) for s in SPLITS},
            "distribucion_clases":{s:torch.bincount(data[s][1],minlength=2).tolist() for s in SPLITS}}

# carga de datos
@lru_cache(maxsize=1)
def _prepared():
    data,report=clean_splits(common.load_pneumonia())
    report["dataset_sha256"]=fingerprint(data)
    report["dataset_fingerprint_method"]=METHOD
    if any(report[k] for k in ("train_val","train_test","val_test")):
        raise RuntimeError("Persisten duplicados entre particiones")
    print("AUDITORIA UD7:",json.dumps(report,ensure_ascii=False))
    return data,report

# auditoria anti-leakage
def fingerprint(data):
    h=hashlib.sha256()
    for s in SPLITS:
        h.update(s.encode())
        for t in data[s]:
            a=t.detach().cpu().contiguous().numpy()
            h.update(str(a.dtype).encode())
            h.update(str(a.shape).encode())
            h.update(a.tobytes())
    return h.hexdigest()

# carga de datos
def load_pneumonia():
    return _prepared()[0]

# auditoria anti-leakage
def dataset_fingerprint(unidad="UD7"):
    if unidad not in ("UD6","UD7"):
        raise ValueError("Esta huella solo cubre datos visuales")
    return _prepared()[1]["dataset_sha256"]

# auditoria anti-leakage
def audit_report():
    return dict(_prepared()[1])

# auditoria anti-leakage
def verify_checkpoint(checkpoint, unidad="UD7"):
    if checkpoint.get("dataset_sha256")!=dataset_fingerprint(unidad):
        raise RuntimeError("Checkpoint sin huella de los splits UD7 actuales: reentrene con esta versión.")

# checkpoints
def register_checkpoint(nombre,ruta_relativa,unidad,descripcion,metricas=None):
    common.register_checkpoint(nombre,ruta_relativa,unidad,descripcion,metricas)
    path=Path(common.project_root())/"models/manifest_models.json"
    obj=json.loads(path.read_text(encoding="utf-8"))
    for item in obj["checkpoints"]:
        if item["nombre"]==nombre:
            item["dataset_sha256"]=dataset_fingerprint(unidad)
            item["dataset_fingerprint_method"]=METHOD
            break
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding="utf-8")

# auditoria anti-leakage
def matching_file_hashes():
    data=load_pneumonia()
    hashes={dataset_fingerprint()}
    for p in (Path(common.project_root())/"data").rglob("*pneumonia*.npz"):
        try:
            with np.load(p,allow_pickle=False) as z:
                matches=True
                for s in SPLITS:
                    X,y=data[s]
                    arr=z[f"{s}_images"]
                    if arr.ndim==4 and arr.shape[-1]==1: arr=arr[...,0]
                    expected=(X.numpy()[:,0]*255).round().astype(np.uint8)
                    if not np.array_equal(arr,expected) or not np.array_equal(z[f"{s}_labels"].reshape(-1),y.numpy()):
                        matches=False; break
                if matches:
                    with p.open("rb") as f: hashes.add(hashlib.file_digest(f,"sha256").hexdigest())
        except (OSError,KeyError,ValueError):
            continue
    return hashes
