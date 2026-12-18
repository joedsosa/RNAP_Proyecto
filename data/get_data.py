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
ECG_FILE_PAC = ECG_DIR / "mitbih_beats_187_paciente.npz"
SPLITS_JSON = DATA / "splits.json"

IMG_CLASSES = ["normal", "neumonia"]
SPLITS = ["train", "val", "test"]
SAME_PATIENT = [(201, 202)]
ECG_CLASSES = ["N", "S", "V", "F", "Q"]
AAMI = {**{s: "N" for s in "NLRej"}, **{s: "S" for s in "AaJS"}, **{s: "V" for s in "VE"}, "F": "F", "/": "Q", "f": "Q", "Q": "Q"}
MITBIH_RECORDS = [100, 101, 103, 105, 106, 108, 109, 111, 112, 113, 114, 115, 116, 117, 118, 119, 121, 122,
                  123, 124, 200, 201, 202, 203, 205, 207, 208, 209, 210, 212, 213, 214, 215, 219, 220, 221,
                  222, 223, 228, 230, 231, 232, 233, 234]
RECORDS_5C = sorted(MITBIH_RECORDS + [107, 217])
FRAC_TRAIN, FRAC_VAL = 0.70, 0.15
PURGA = 1
WIN_BEFORE, WIN_AFTER = 90, 97
MANIFEST_COLS = ["ruta", "modalidad", "split", "tamano_kb", "fuente_open_data", "licencia", "ground_truth",
                 "dataset", "n_muestras", "distribucion_clases", "notas"]


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


# descarga de imagenes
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


# descarga y armado del ecg
def ecg_split_records():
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


def read_beats(wfdb, tmp, r):
    rec = wfdb.rdrecord(str(tmp / str(r)))
    if "MLII" not in rec.sig_name:
        raise AssertionError(f"el registro {r} no tiene derivacion MLII: {rec.sig_name}")
    sig = rec.p_signal[:, rec.sig_name.index("MLII")].astype(np.float32)
    ann = wfdb.rdann(str(tmp / str(r)), "atr")
    xs, ys, ps = [], [], []
    for pos, sym in zip(ann.sample, ann.symbol):
        c = AAMI.get(sym)
        if c is None or pos - WIN_BEFORE < 0 or pos + WIN_AFTER > len(sig):
            continue
        xs.append(sig[pos - WIN_BEFORE:pos + WIN_AFTER])
        ys.append(ECG_CLASSES.index(c))
        ps.append(int(pos))
    order = np.argsort(ps, kind="stable")
    return (np.stack(xs).astype(np.float32)[order], np.array(ys, dtype=np.int64)[order],
            np.array(ps, dtype=np.int64)[order])


def chrono_slices(n):
    a = int(n * FRAC_TRAIN)
    b = a + int(n * FRAC_VAL)
    return {"train": (0, a), "val": (a + PURGA, b), "test": (b + PURGA, n)}


def _pack(parts):
    return (np.concatenate([p[0] for p in parts]).astype(np.float32), np.concatenate([p[1] for p in parts]),
            np.concatenate([p[2] for p in parts]), np.concatenate([p[3] for p in parts]))


def build_chrono(beats):
    out = {}
    parts = {s: [] for s in SPLITS}
    for r in sorted(beats):
        x, y, pos = beats[r]
        for s, (a, b) in chrono_slices(len(y)).items():
            parts[s].append((x[a:b], y[a:b], np.full(b - a, r, dtype=np.int64), pos[a:b]))
    for s in SPLITS:
        x, y, rr, pp = _pack(parts[s])
        out.update({f"x_{s}": x, f"y_{s}": y, f"rec_{s}": rr, f"pos_{s}": pp})
        print(f"[ecg/cronologico] {s}: {len(y)} latidos de {len(set(rr.tolist()))} registros")
    return out


def build_patient(beats):
    out = {}
    split_recs = ecg_split_records()
    for s in SPLITS:
        parts = []
        for r in split_recs[s]:
            x, y, pos = beats[r]
            keep = y < len(ECG_CLASSES) - 1
            parts.append((x[keep], y[keep], np.full(int(keep.sum()), r, dtype=np.int64), pos[keep]))
        x, y, rr, pp = _pack(parts)
        out.update({f"x_{s}": x, f"y_{s}": y, f"rec_{s}": rr})
        print(f"[ecg/paciente] {s}: {len(y)} latidos de {len(split_recs[s])} registros")
    return out


def _ecg_actual(path, clave):
    if not path.exists():
        return False
    return clave in np.load(path).files


def get_series(rehacer=False):
    ECG_DIR.mkdir(parents=True, exist_ok=True)
    falta_main = rehacer or not _ecg_actual(ECG_FILE, "pos_train")
    falta_pac = rehacer or not ECG_FILE_PAC.exists()
    if not (falta_main or falta_pac):
        print(f"[ecg] ya existen {ECG_FILE.name} y {ECG_FILE_PAC.name}: no se sobrescriben (use --rehacer-ecg)")
        return
    import wfdb

    tmp = Path(tempfile.mkdtemp(prefix="mitbih_"))
    try:
        print("[ecg] descargando MIT-BIH Arrhythmia desde PhysioNet (temporal) ...")
        wfdb.dl_database("mitdb", str(tmp), records=[str(r) for r in RECORDS_5C], annotators=["atr"])
        beats = {r: read_beats(wfdb, tmp, r) for r in RECORDS_5C}
        if falta_main:
            np.savez_compressed(ECG_FILE, **build_chrono(beats), classes=np.array(ECG_CLASSES))
            print(f"[ecg] OK -> {ECG_FILE.relative_to(DATA.parent)}")
        if falta_pac:
            np.savez_compressed(ECG_FILE_PAC, **build_patient(beats), classes=np.array(ECG_CLASSES[:-1]))
            print(f"[ecg] OK -> {ECG_FILE_PAC.relative_to(DATA.parent)}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# auditoria anti-leakage
def duplicate_indices(d):
    seen, drop = set(), {}
    for s in SPLITS:
        hs = [hashlib.md5(a.tobytes()).hexdigest() for a in d[f"{s}_images"]]
        drop[s] = [i for i, h in enumerate(hs) if h in seen]
        seen.update(hs)
    return drop


def _overlaps(d, drop):
    h = {s: {hashlib.md5(a.tobytes()).hexdigest() for i, a in enumerate(d[f"{s}_images"]) if i not in set(drop.get(s, []))}
         for s in SPLITS}
    return {"train_val": len(h["train"] & h["val"]), "train_test": len(h["train"] & h["test"]),
            "val_test": len(h["val"] & h["test"])}


# auditoria anti-leakage
def audit_chrono(d):
    recs = sorted({int(r) for sp in SPLITS for r in np.unique(d[f"rec_{sp}"])})
    for r in recs:
        lim = {}
        for sp in SPLITS:
            p = d[f"pos_{sp}"][d[f"rec_{sp}"] == r]
            lim[sp] = (int(p.min()), int(p.max())) if len(p) else None
        orden = [lim[sp] for sp in SPLITS if lim[sp] is not None]
        for a, b in zip(orden, orden[1:]):
            if not a[1] < b[0]:
                raise AssertionError(f"FUGA temporal en el registro {r}: un split posterior empieza antes de que termine el anterior")
    n = {sp: int(len(d[f"y_{sp}"])) for sp in SPLITS}
    tot = sum(n.values())
    return {"orden_temporal_ok": True, "registros": len(recs), "latidos": n,
            "proporciones": {sp: round(n[sp] / tot, 3) for sp in SPLITS}, "purga_latidos_por_frontera": PURGA,
            "clases": [str(c) for c in d["classes"]]}


# auditoria anti-leakage
def audit():
    rep = {}
    if IMG_FILE.exists():
        d = np.load(IMG_FILE)
        drop = duplicate_indices(d)
        rep["imagenes_repetidas_split_oficial"] = _overlaps(d, {})
        rep["imagenes_eliminadas_por_split"] = {s: len(drop[s]) for s in SPLITS}
        rep["imagenes_repetidas"] = _overlaps(d, drop)
        rep["n_imagenes_tras_limpieza"] = {s: int(len(d[f"{s}_labels"]) - len(drop[s])) for s in SPLITS}
    if ECG_FILE.exists():
        d = np.load(ECG_FILE)
        if "pos_train" in d.files:
            rep["ecg_cronologico"] = audit_chrono(d)
    if ECG_FILE_PAC.exists():
        d = np.load(ECG_FILE_PAC)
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
            print(f"  FUGA: registros del mismo paciente repartidos en splits distintos: {mismo}")
    print("[auditoria]", json.dumps(rep))
    if any(rep.get("pacientes_compartidos_ecg", {}).values()) or rep.get("mismo_paciente_en_splits_distintos"):
        raise AssertionError("FUGA: hay pacientes del ECG en mas de un split (incluye los registros 201 y 202, que son del mismo paciente)")
    if any(rep.get("imagenes_repetidas", {}).values()):
        raise AssertionError("FUGA: quedan imagenes repetidas entre splits despues de la limpieza")
    (DATA / "auditoria_splits.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep


# manifest y cuota de 300 mb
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
    for path, modo, clases, nota in [
        (ECG_FILE, "cronologica", ECG_CLASSES,
         "particion CRONOLOGICA 70/15/15 dentro de cada registro (purga de 1 latido por frontera); 46 registros con MLII; "
         "5 clases AAMI; latidos de 187 muestras en mV sin normalizar (scaler solo sobre train en UD9)"),
        (ECG_FILE_PAC, "por paciente", ECG_CLASSES[:-1],
         "CONTROL: particion por registro (paciente) en 4 clases; registros 201 y 202 (mismo paciente) juntos en train; "
         "latidos en mV sin normalizar")]:
        if not path.exists():
            continue
        d = np.load(path)
        for s in ["train", "val", "test"]:
            y, r = d[f"y_{s}"], d[f"rec_{s}"]
            rows.append({
                "ruta": f"data/ecg/{path.name}", "modalidad": "serie_temporal_ecg", "split": s,
                "tamano_kb": round(path.stat().st_size / 1024, 1),
                "fuente_open_data": "MIT-BIH Arrhythmia Database (PhysioNet, mitdb)",
                "licencia": "ODC-By 1.0",
                "ground_truth": "anotaciones de latidos de cardiologos agrupadas en clases AAMI " + "/".join(clases),
                "dataset": "MIT-BIH Arrhythmia", "n_muestras": int(len(y)),
                "distribucion_clases": json.dumps({c: int((y == k).sum()) for k, c in enumerate(clases)}),
                "notas": f"{nota}; registros: {sorted(np.unique(r).tolist())}",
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
