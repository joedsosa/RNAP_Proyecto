import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
import torch

SEED = 42
IMG_CLASSES = ["normal", "neumonia"]
IMG_SIZE = 64

ABLATION_COLS = ["Unidad", "Modelo", "Params_Entrenables", "Pct_Params_Entrenables",
                 "Tiempo_Entreno_s", "Metrica_Test_Nombre", "Metrica_Test_Valor"]


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def project_root():
    return Path(__file__).resolve().parents[2]


def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


# datos de imagen
NPZ_MD5 = {64: "8f4eceb4ccffa70c672198ea285246c6"}


# descarga de dataset
def _ensure_npz(root, size):
    import subprocess
    import urllib.request

    fname = "pneumoniamnist.npz" if size == 28 else f"pneumoniamnist_{size}.npz"
    dest = Path(root) / fname
    md5 = NPZ_MD5.get(size)
    ok = lambda: dest.exists() and (md5 is None or hashlib.md5(dest.read_bytes()).hexdigest() == md5)
    if ok():
        return dest
    url = f"https://zenodo.org/records/10519652/files/{fname}?download=1"
    print(f"Descargando {fname} desde Zenodo ...")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=300) as r:
            dest.write_bytes(r.read())
    except Exception as e:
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


# auditoria anti-leakage
def _md5_images(X):
    arr = (X.numpy() * 255).round().astype(np.uint8)
    return [hashlib.md5(a.tobytes()).hexdigest() for a in arr]


# auditoria anti-leakage
def drop_cross_split_duplicates(data):
    seen, removed, out = set(), {}, {}
    for split in ["train", "val", "test"]:
        X, y = data[split]
        hs = _md5_images(X)
        keep = torch.tensor([h not in seen for h in hs], dtype=torch.bool)
        removed[split] = int((~keep).sum())
        seen.update(hs)
        out[split] = (X[keep], y[keep])
    return out, removed


# carga de datos
def load_pneumonia(size=IMG_SIZE, root=None, dedup=True):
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


# auditoria anti-leakage
def audit_image_splits(data):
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


# preprocesamiento
def image_to_tensor(image, size=IMG_SIZE):
    import torch.nn.functional as F

    if isinstance(image, torch.Tensor):
        x = image.detach().float().cpu()
    else:
        x = torch.tensor(np.asarray(image), dtype=torch.float32)
    if x.max() > 1.0:
        x = x / 255.0
    if x.dim() == 3 and x.shape[-1] in (3, 4):
        x = x[..., :3].mean(-1)
    if x.dim() == 3 and x.shape[0] in (1, 3):
        x = x.mean(0)
    while x.dim() < 4:
        x = x.unsqueeze(0)
    if x.shape[-1] != size or x.shape[-2] != size:
        x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
    return x.clamp(0, 1)


# registro de experimentos y checkpoints
def upsert_ablation(rows, unidades):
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


# checkpoints
def register_checkpoint(nombre, ruta_relativa, unidad, descripcion, metricas=None):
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
