"""backend/services/common.py - Utilidades compartidas de Capa 2 (acceso a datos de imagen y registro de artefactos).

- load_pneumonia(): descarga PneumoniaMNIST (MedMNIST v2, CC BY 4.0) con sus SPLITS OFICIALES
  train/val/test en data/vision/ y la devuelve como tensores. Los splits oficiales traen imagenes
  repetidas entre train y val: se quitan de val (train no se toca). No hay augmentation aqui:
  cualquier augmentation se aplica despues, solo sobre train.
- audit_image_splits(): busca imagenes repetidas entre splits (control de leakage).
- upsert_ablation(): actualiza experiments/ablation_summary.csv sin borrar las filas de otras unidades.
- register_checkpoint(): registra cada checkpoint en models/manifest_models.json.

Sin dependencias de interfaz (nada de gradio/streamlit) ni rutas absolutas: todo se resuelve
desde la raiz del proyecto.
"""
import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
import torch

SEED = 42
IMG_CLASSES = ["normal", "neumonia"]   # etiquetas oficiales de PneumoniaMNIST: 0 = normal, 1 = neumonia
IMG_SIZE = 64

ABLATION_COLS = ["Unidad", "Modelo", "Params_Entrenables", "Pct_Params_Entrenables",
                 "Tiempo_Entreno_s", "Metrica_Test_Nombre", "Metrica_Test_Valor"]


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def project_root():
    # backend/services/common.py -> raiz = 2 niveles arriba
    return Path(__file__).resolve().parents[2]


def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


# ------------------------------------------------------------------ datos de imagen (Capa 1 -> Capa 2)
NPZ_MD5 = {64: "8f4eceb4ccffa70c672198ea285246c6"}


def _ensure_npz(root, size):
    """Descarga pneumoniamnist_<size>.npz desde Zenodo (fuente oficial de MedMNIST) si no esta, y verifica el MD5."""
    import subprocess
    import urllib.request

    fname = "pneumoniamnist.npz" if size == 28 else f"pneumoniamnist_{size}.npz"
    dest = Path(root) / fname
    md5 = NPZ_MD5.get(size)
    ok = lambda: dest.exists() and (md5 is None or hashlib.md5(dest.read_bytes()).hexdigest() == md5)  # noqa: E731
    if ok():
        return dest
    url = f"https://zenodo.org/records/10519652/files/{fname}?download=1"
    print(f"Descargando {fname} desde Zenodo ...")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=300) as r:
            dest.write_bytes(r.read())
    except Exception as e:  # respaldo: curl / wget (disponibles en Colab)
        print(f"  urllib fallo ({e}); probando con curl/wget")
        for cmd in (["curl", "-sSL", "-o", str(dest), url], ["wget", "-q", "-O", str(dest), url]):
            try:
                subprocess.run(cmd, check=True)
                break
            except Exception:
                continue
    if not ok():
        raise RuntimeError(f"No se pudo descargar {fname}. Descarguelo de {url} y pongalo en {root}")
    return dest


def _md5_images(X):
    arr = (X.numpy() * 255).round().astype(np.uint8)
    return [hashlib.md5(a.tobytes()).hexdigest() for a in arr]


def drop_cross_split_duplicates(data):
    """Quita imagenes repetidas entre splits (anti-leakage), con el orden train -> val -> test.

    Se conserva TRAIN completo y se eliminan de val (y de test, si hubiera) las imagenes identicas a las de
    un split anterior. Asi el entrenamiento no cambia y la validacion/prueba quedan limpias.
    Devuelve (data_limpia, {'train': 0, 'val': n_quitadas, 'test': n_quitadas}).
    """
    seen, removed, out = set(), {}, {}
    for split in ["train", "val", "test"]:
        X, y = data[split]
        hs = _md5_images(X)
        keep = torch.tensor([h not in seen for h in hs], dtype=torch.bool)
        removed[split] = int((~keep).sum())
        seen.update(hs)
        out[split] = (X[keep], y[keep])
    return out, removed


def load_pneumonia(size=IMG_SIZE, root=None, dedup=True):
    """Devuelve {'train'|'val'|'test': (X[N,1,H,W] float32 en [0,1], y[N] int64)} con los splits oficiales.

    Con dedup=True (por defecto) se eliminan de val/test las imagenes repetidas en un split anterior.
    """
    import medmnist

    root = Path(root) if root else project_root() / "data" / "vision"
    root.mkdir(parents=True, exist_ok=True)
    _ensure_npz(root, size)
    out = {}
    for split in ["train", "val", "test"]:
        ds = medmnist.PneumoniaMNIST(split=split, download=False, size=size, root=str(root))
        X = torch.tensor(np.asarray(ds.imgs), dtype=torch.float32).unsqueeze(1) / 255.0
        y = torch.tensor(np.asarray(ds.labels).reshape(-1), dtype=torch.long)
        out[split] = (X, y)
    if dedup:
        out, removed = drop_cross_split_duplicates(out)
        if any(removed.values()):
            print(f"[datos] imagenes repetidas eliminadas (train se conserva completo): {removed}")
    return out


def audit_image_splits(data):
    """Cuenta imagenes identicas (mismo hash de pixeles) compartidas entre splits."""
    hashes = {}
    for split, (X, _) in data.items():
        arr = (X.numpy() * 255).round().astype(np.uint8)
        hashes[split] = {hashlib.md5(a.tobytes()).hexdigest() for a in arr}
    rep = {
        "train_val": len(hashes["train"] & hashes["val"]),
        "train_test": len(hashes["train"] & hashes["test"]),
        "val_test": len(hashes["val"] & hashes["test"]),
    }
    rep["n"] = {s: int(len(data[s][1])) for s in data}
    rep["distribucion_clases"] = {s: torch.bincount(data[s][1], minlength=2).tolist() for s in data}
    return rep


def image_to_tensor(image, size=IMG_SIZE):
    """Convierte la imagen que manda la Capa 3 (PIL, numpy HxW / HxWx3, uint8 o float) en tensor [1,1,size,size] en [0,1]."""
    import torch.nn.functional as F

    if isinstance(image, torch.Tensor):
        x = image.detach().float().cpu()
    else:
        x = torch.tensor(np.asarray(image), dtype=torch.float32)
    if x.max() > 1.0:
        x = x / 255.0
    if x.dim() == 3 and x.shape[-1] in (3, 4):      # HxWxC -> escala de grises
        x = x[..., :3].mean(-1)
    if x.dim() == 3 and x.shape[0] in (1, 3):       # CxHxW -> escala de grises
        x = x.mean(0)
    while x.dim() < 4:
        x = x.unsqueeze(0)
    if x.shape[-1] != size or x.shape[-2] != size:
        x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
    return x.clamp(0, 1)


# ------------------------------------------------------------------ registro de experimentos y checkpoints
def upsert_ablation(rows, unidades):
    """Reemplaza en experiments/ablation_summary.csv las filas de las unidades indicadas y conserva las demas."""
    import pandas as pd

    path = project_root() / "experiments" / "ablation_summary.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame(rows, columns=ABLATION_COLS)
    if path.exists() and path.stat().st_size > 0:
        old = pd.read_csv(path)
        old = old[~old["Unidad"].isin(unidades)] if "Unidad" in old.columns else pd.DataFrame(columns=ABLATION_COLS)
        df = pd.concat([old, new], ignore_index=True)
    else:
        df = new
    df.to_csv(path, index=False)
    return df


def register_checkpoint(nombre, ruta_relativa, unidad, descripcion, metricas=None):
    """Agrega o actualiza un checkpoint en models/manifest_models.json."""
    path = project_root() / "models" / "manifest_models.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        man = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        man = {}
    ckpts = [c for c in man.get("checkpoints", []) if c.get("nombre") != nombre]
    full = project_root() / ruta_relativa
    ckpts.append({
        "nombre": nombre,
        "unidad": unidad,
        "ruta": ruta_relativa.replace(os.sep, "/"),
        "tamano_MB": round(full.stat().st_size / 1024 ** 2, 2) if full.exists() else None,
        "descripcion": descripcion,
        "metricas_test": metricas or {},
        "seed": SEED,
    })
    man["checkpoints"] = sorted(ckpts, key=lambda c: c["nombre"])
    path.write_text(json.dumps(man, indent=2, ensure_ascii=False), encoding="utf-8")
