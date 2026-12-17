"""data/get_data.py - Ingesta reproducible de Open Data (Capa 1). Equipo 3. SEED = 42, limite 300 MB.

Que hace:
  1. Imagenes: descarga PneumoniaMNIST 64x64 (MedMNIST v2, Zenodo, CC BY 4.0) en data/vision/ con sus
     SPLITS OFICIALES train/val/test (estratificados por los autores) y verifica el MD5.
     No se aplica augmentation aqui: la augmentation se hace despues, solo sobre train, en la Capa 2.
  2. Series (ECG): si no existe data/ecg/mitbih_beats_187.npz, lo construye desde MIT-BIH Arrhythmia
     (PhysioNet, ODC-By 1.0):
       - derivacion MLII, ventanas de 187 muestras (~0.52 s a 360 Hz) centradas en cada pico R anotado;
       - clases AAMI: N, S, V, F (la clase Q y los registros con marcapasos 102/104/107/217 se descartan);
       - particion POR REGISTRO (paciente) 70/15/15: el reparto de registros se lee de data/splits.json (fuente de
         verdad, el mismo con el que se entreno UD9); solo si ese archivo no existe se sortea con SEED = 42;
       - dentro de cada split los latidos quedan en orden cronologico;
       - se guardan en mV SIN normalizar: el scaler se ajusta solo con train en la Capa 2 (UD9).
     Si el archivo ya existe NO se sobrescribe (UD9 ya esta entrenado con el); use --rehacer-ecg para regenerarlo.
     Los splits oficiales traen imagenes IDENTICAS en train y val: se quitan de val (train no se toca).
     La misma limpieza la aplica backend/services/common.py::load_pneumonia al cargar los datos.
  3. Auditoria anti-leakage: imagenes repetidas entre splits (antes y despues de la limpieza) y pacientes
     compartidos entre splits (incluye el aviso de registros que son del mismo paciente).
  4. Escribe data/manifest.csv (fuente, licencia, split, tamano y etiquetas de cada dataset) y revisa la cuota.

Uso (desde la raiz del proyecto):
    python data/get_data.py                 # descarga lo que falte + auditoria + manifest
    python data/get_data.py --solo-manifest # solo audita y reescribe manifest.csv con lo que ya existe
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
import urllib.request
from pathlib import Path

import numpy as np

SEED = 42
DATA = Path(__file__).resolve().parent
VISION_DIR = DATA / "vision"
ECG_DIR = DATA / "ecg"
IMG_FILE = VISION_DIR / "pneumoniamnist_64.npz"
IMG_URL = "https://zenodo.org/records/10519652/files/pneumoniamnist_64.npz?download=1"
IMG_MD5 = "8f4eceb4ccffa70c672198ea285246c6"
ECG_FILE = ECG_DIR / "mitbih_beats_187.npz"
SPLITS_JSON = DATA / "splits.json"

IMG_CLASSES = ["normal", "neumonia"]
SPLITS = ["train", "val", "test"]
SAME_PATIENT = [(201, 202)]   # segun la documentacion de MIT-BIH, 201 y 202 son del mismo paciente
ECG_CLASSES = ["N", "S", "V", "F"]
AAMI = {**{s: "N" for s in "NLRej"}, **{s: "S" for s in "AaJS"}, **{s: "V" for s in "VE"}, "F": "F"}
MITBIH_RECORDS = [100, 101, 103, 105, 106, 108, 109, 111, 112, 113, 114, 115, 116, 117, 118, 119, 121, 122,
                  123, 124, 200, 201, 202, 203, 205, 207, 208, 209, 210, 212, 213, 214, 215, 219, 220, 221,
                  222, 223, 228, 230, 231, 232, 233, 234]          # 44 registros (sin 102, 104, 107, 217)
WIN_BEFORE, WIN_AFTER = 90, 97                                     # 90 + 97 = 187 muestras
MANIFEST_COLS = ["ruta", "modalidad", "split", "tamano_kb", "fuente_open_data", "licencia", "ground_truth",
                 "dataset", "n_muestras", "distribucion_clases", "notas"]


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


# ------------------------------------------------------------------ 1. imagenes
def get_images():
    VISION_DIR.mkdir(parents=True, exist_ok=True)
    if IMG_FILE.exists() and md5(IMG_FILE) == IMG_MD5:
        print(f"[imagenes] ya existe {IMG_FILE.name} (MD5 correcto)")
        return
    print(f"[imagenes] descargando {IMG_FILE.name} desde Zenodo ...")
    try:
        req = urllib.request.Request(IMG_URL, headers={"User-Agent": "rnap-get-data"})
        with urllib.request.urlopen(req, timeout=300) as r:
            IMG_FILE.write_bytes(r.read())
    except Exception as e:
        print(f"  urllib fallo ({e}); probando con curl/wget")
        for cmd in (["curl", "-sSL", "-o", str(IMG_FILE), IMG_URL], ["wget", "-q", "-O", str(IMG_FILE), IMG_URL]):
            try:
                subprocess.run(cmd, check=True)
                break
            except Exception:
                continue
    if not IMG_FILE.exists() or md5(IMG_FILE) != IMG_MD5:
        raise RuntimeError(f"No se pudo descargar {IMG_FILE.name}. Descarguelo de {IMG_URL} a {VISION_DIR}")
    print("[imagenes] OK (MD5 verificado)")


# ------------------------------------------------------------------ 2. series ECG
def ecg_split_records():
    """Reparto de registros MIT-BIH por split.

    Fuente de verdad: data/splits.json (el reparto auditado, con el que se entreno UD9). Asi una instalacion limpia
    reconstruye EXACTAMENTE los mismos splits. Solo si no existe se sortea con SEED = 42 y se guarda en ese archivo.
    """
    if SPLITS_JSON.exists():
        rec = json.loads(SPLITS_JSON.read_text(encoding="utf-8"))["ecg_records"]
        allr = [r for s in SPLITS for r in rec[s]]
        if len(set(allr)) != len(allr) or sorted(allr) != sorted(MITBIH_RECORDS):
            raise AssertionError("data/splits.json no coincide con los 44 registros de MIT-BIH (o repite registros)")
        print("[ecg] reparto de registros leido de data/splits.json")
        return {s: sorted(rec[s]) for s in SPLITS}
    rng = np.random.RandomState(SEED)
    recs = list(MITBIH_RECORDS)
    rng.shuffle(recs)
    n_tr, n_va = round(len(recs) * 0.70), round(len(recs) * 0.15)
    split_recs = {"train": sorted(recs[:n_tr]), "val": sorted(recs[n_tr:n_tr + n_va]), "test": sorted(recs[n_tr + n_va:])}
    SPLITS_JSON.write_text(json.dumps({"ecg_records": split_recs, "criterion": "split por registro, shuffle SEED=42"},
                                      indent=2), encoding="utf-8")
    print("[ecg] reparto de registros sorteado con SEED=42 y guardado en data/splits.json")
    return split_recs


def get_series(rehacer=False):
    ECG_DIR.mkdir(parents=True, exist_ok=True)
    if ECG_FILE.exists() and not rehacer:
        print(f"[ecg] ya existe {ECG_FILE.name}: no se sobrescribe (use --rehacer-ecg para regenerarlo)")
        return
    import wfdb  # pip install wfdb

    split_recs = ecg_split_records()

    tmp = Path(tempfile.mkdtemp(prefix="mitbih_"))          # los crudos (~100 MB) NO se guardan en /data
    try:
        print("[ecg] descargando MIT-BIH Arrhythmia desde PhysioNet (temporal) ...")
        wfdb.dl_database("mitdb", str(tmp), records=[str(r) for r in MITBIH_RECORDS], annotators=["atr"])
        out = {}
        for split, rlist in split_recs.items():
            xs, ys, rs = [], [], []
            for r in rlist:
                rec = wfdb.rdrecord(str(tmp / str(r)))
                ch = rec.sig_name.index("MLII") if "MLII" in rec.sig_name else 0
                sig = rec.p_signal[:, ch].astype(np.float32)
                ann = wfdb.rdann(str(tmp / str(r)), "atr")
                for pos, sym in zip(ann.sample, ann.symbol):       # orden cronologico
                    c = AAMI.get(sym)
                    if c is None or pos - WIN_BEFORE < 0 or pos + WIN_AFTER > len(sig):
                        continue
                    xs.append(sig[pos - WIN_BEFORE:pos + WIN_AFTER])
                    ys.append(ECG_CLASSES.index(c))
                    rs.append(r)
            out[f"x_{split}"] = np.stack(xs).astype(np.float32)
            out[f"y_{split}"] = np.array(ys, dtype=np.int64)
            out[f"rec_{split}"] = np.array(rs, dtype=np.int64)
            print(f"[ecg] {split}: {len(ys)} latidos de {len(rlist)} registros")
        np.savez_compressed(ECG_FILE, **out, classes=np.array(ECG_CLASSES))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"[ecg] OK -> {ECG_FILE.relative_to(DATA.parent)}")


# ------------------------------------------------------------------ 3. auditoria anti-leakage
def duplicate_indices(d):
    """Indices, por split, de imagenes identicas a las de un split anterior (orden train -> val -> test).

    Train nunca se toca. Es la misma regla que backend/services/common.py::drop_cross_split_duplicates.
    """
    seen, drop = set(), {}
    for s in SPLITS:
        hs = [hashlib.md5(a.tobytes()).hexdigest() for a in d[f"{s}_images"]]
        drop[s] = [i for i, h in enumerate(hs) if h in seen]
        seen.update(hs)
    return drop


def _overlaps(d, drop):
    """Imagenes repetidas entre pares de splits, ignorando las filas en `drop`."""
    h = {s: {hashlib.md5(a.tobytes()).hexdigest() for i, a in enumerate(d[f"{s}_images"]) if i not in set(drop.get(s, []))}
         for s in SPLITS}
    return {"train_val": len(h["train"] & h["val"]), "train_test": len(h["train"] & h["test"]),
            "val_test": len(h["val"] & h["test"])}


def audit():
    rep = {}
    if IMG_FILE.exists():
        d = np.load(IMG_FILE)
        drop = duplicate_indices(d)
        rep["imagenes_repetidas_split_oficial"] = _overlaps(d, {})
        rep["imagenes_eliminadas_por_split"] = {s: len(drop[s]) for s in SPLITS}
        rep["imagenes_repetidas"] = _overlaps(d, drop)          # tras la limpieza: debe ser 0
        rep["n_imagenes_tras_limpieza"] = {s: int(len(d[f"{s}_labels"]) - len(drop[s])) for s in SPLITS}
    if ECG_FILE.exists():
        d = np.load(ECG_FILE)
        r = {s: set(np.unique(d[f"rec_{s}"]).tolist()) for s in ["train", "val", "test"]}
        rep["pacientes_compartidos_ecg"] = {"train_val": len(r["train"] & r["val"]),
                                            "train_test": len(r["train"] & r["test"]),
                                            "val_test": len(r["val"] & r["test"])}
        rep["registros_por_split_ecg"] = {s: sorted(v) for s, v in r.items()}
        mismo = []
        for grp in SAME_PATIENT:
            where = sorted({s for s in r if any(x in r[s] for x in grp)})
            if len(where) > 1:
                mismo.append({"registros": list(grp), "splits": where})
        rep["mismo_paciente_en_splits_distintos"] = mismo
        if mismo:
            print(f"  AVISO: registros del mismo paciente repartidos en splits distintos: {mismo}")
    print("[auditoria]", json.dumps(rep))
    if any(rep.get("pacientes_compartidos_ecg", {}).values()):
        raise AssertionError("FUGA: hay pacientes del ECG en mas de un split")
    if any(rep.get("imagenes_repetidas", {}).values()):
        raise AssertionError("FUGA: quedan imagenes repetidas entre splits despues de la limpieza")
    (DATA / "auditoria_splits.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep


# ------------------------------------------------------------------ 4. manifest + cuota
def write_manifest():
    import pandas as pd

    rows = []
    if IMG_FILE.exists():
        d = np.load(IMG_FILE)
        drop = duplicate_indices(d)
        for s in ["train", "val", "test"]:
            y = d[f"{s}_labels"].reshape(-1)
            keep = np.ones(len(y), dtype=bool)
            keep[drop[s]] = False
            y = y[keep]
            limpieza = (f"; limpieza anti-leakage: {len(drop[s])} imagenes repetidas en un split anterior eliminadas"
                        if drop[s] else "")
            rows.append({
                "ruta": "data/vision/pneumoniamnist_64.npz", "modalidad": "imagen", "split": s,
                "tamano_kb": round(IMG_FILE.stat().st_size / 1024, 1),
                "fuente_open_data": "MedMNIST v2 - PneumoniaMNIST 64x64 (Zenodo 10519652)",
                "licencia": "CC BY 4.0",
                "ground_truth": "etiquetas oficiales: 0 = normal, 1 = neumonia",
                "dataset": "PneumoniaMNIST", "n_muestras": int(len(y)),
                "distribucion_clases": json.dumps({c: int((y == k).sum()) for k, c in enumerate(IMG_CLASSES)}),
                "notas": "split oficial estratificado; augmentation solo sobre train en Capa 2; MD5 " + IMG_MD5 + limpieza,
            })
    if ECG_FILE.exists():
        d = np.load(ECG_FILE)
        for s in ["train", "val", "test"]:
            y, r = d[f"y_{s}"], d[f"rec_{s}"]
            rows.append({
                "ruta": "data/ecg/mitbih_beats_187.npz", "modalidad": "serie_temporal_ecg", "split": s,
                "tamano_kb": round(ECG_FILE.stat().st_size / 1024, 1),
                "fuente_open_data": "MIT-BIH Arrhythmia Database (PhysioNet, mitdb)",
                "licencia": "ODC-By 1.0",
                "ground_truth": "anotaciones de latidos de cardiologos agrupadas en clases AAMI N/S/V/F",
                "dataset": "MIT-BIH Arrhythmia", "n_muestras": int(len(y)),
                "distribucion_clases": json.dumps({c: int((y == k).sum()) for k, c in enumerate(ECG_CLASSES)}),
                "notas": f"particion por paciente; registros: {sorted(np.unique(r).tolist())}; "
                         "latidos de 187 muestras en mV sin normalizar (scaler solo sobre train en UD9)",
            })
    df = pd.DataFrame(rows, columns=MANIFEST_COLS)
    df.to_csv(DATA / "manifest.csv", index=False)
    total = sum(p.stat().st_size for p in DATA.rglob("*") if p.is_file()) / 1024 ** 2
    print(f"[manifest] {len(df)} filas -> data/manifest.csv")
    print(f"[cuota] /data = {total:.1f} MB / 300 MB -> {'CUMPLE' if total <= 300 else 'EXCEDE'}")
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Ingesta reproducible de datos (Capa 1) - Equipo 3")
    ap.add_argument("--solo-manifest", action="store_true", help="no descarga nada; solo audita y escribe manifest")
    ap.add_argument("--rehacer-ecg", action="store_true", help="regenera el npz del ECG aunque ya exista")
    args = ap.parse_args()
    np.random.seed(SEED)
    if not args.solo_manifest:
        get_images()
        get_series(rehacer=args.rehacer_ecg)
    audit()
    print(write_manifest().to_string(index=False))
