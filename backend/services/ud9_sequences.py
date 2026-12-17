"""backend/services/ud9_sequences.py - Capa 2 (Logica DL) para UD9: RNN vs LSTM vs GRU sobre latidos ECG.

Contrato con el orquestador (RNAPBackendService, plantilla oficial):
    run_ud9_seq(seq_window, arch='GRU') -> dict (DTO) con 'riesgo_secuencial' en [0, 1].

Sin dependencias de interfaz (nada de streamlit/gradio) ni rutas hardcodeadas: los checkpoints se
buscan en <raiz_del_proyecto>/models/ o en el ckpt_dir que se pase por argumento.
"""
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, recall_score

SEED = 42
CLASSES = ["N", "S", "V", "F", "Q"]   # 5 clases AAMI (Q = marcapasos / no clasificables). El control por paciente usa las 4 primeras


def set_seed(seed=SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ------------------------------------------------------------------ datos
def load_ecg(npz_path):
    """Carga data/ecg/mitbih_beats_187.npz (generado por get_data.py del Hito 1).

    El archivo guarda los latidos SIN normalizar (mV). Aqui se ajusta el scaler (media/desv.)
    SOLO con x_train y se aplica a train/val/test. Devuelve (data, scaler):
      data   = {'train'|'val'|'test': (X[N, 187, 1] float32, y[N] int64)}
      scaler = {'mean': ..., 'std': ..., 'fit_on': 'train'}
    """
    d = np.load(npz_path)
    xtr = d["x_train"].astype(np.float32)
    scaler = {"mean": float(xtr.mean()), "std": float(xtr.std() + 1e-8), "fit_on": "train"}
    out = {}
    for s in ["train", "val", "test"]:
        X = (d[f"x_{s}"].astype(np.float32) - scaler["mean"]) / scaler["std"]
        out[s] = (torch.tensor(X, dtype=torch.float32).unsqueeze(-1),
                  torch.tensor(d[f"y_{s}"], dtype=torch.long))
    return out, scaler


SAME_PATIENT = [(201, 202)]   # segun la documentacion de MIT-BIH, los registros 201 y 202 son del mismo paciente


def audit_no_leakage(npz_path):
    """Audita el archivo de ECG. Lanza AssertionError si hay fuga. Devuelve {split: registros}.

    - Archivo cronologico (tiene pos_*): dentro de cada registro, todo train ocurre antes que val y val antes que test.
    - Archivo por paciente (sin pos_*): ningun paciente en mas de un split; 201 y 202 cuentan como un solo paciente.
    """
    d = np.load(npz_path)
    r = {s: set(np.unique(d[f"rec_{s}"]).tolist()) for s in ["train", "val", "test"]}
    if "pos_train" in d.files:
        for rec in sorted(set().union(*r.values())):
            lim = []
            for s in ["train", "val", "test"]:
                p = d[f"pos_{s}"][d[f"rec_{s}"] == rec]
                if len(p):
                    lim.append((int(p.min()), int(p.max())))
            for a, b in zip(lim, lim[1:]):
                assert a[1] < b[0], f"Fuga temporal en el registro {rec}: un split posterior empieza antes de que acabe el anterior"
        return {s: sorted(v) for s, v in r.items()}
    assert not (r["train"] & r["val"]), "Fuga train/val"
    assert not (r["train"] & r["test"]), "Fuga train/test"
    assert not (r["val"] & r["test"]), "Fuga val/test"
    for grp in SAME_PATIENT:
        donde = sorted(s for s in r if any(x in r[s] for x in grp))
        assert len(donde) <= 1, f"Fuga: los registros {grp} son del mismo paciente y estan en {donde}"
    return {s: sorted(v) for s, v in r.items()}


def npz_classes(npz_path):
    """Clases guardadas en el .npz (5 en el cronologico, 4 en el control por paciente)."""
    d = np.load(npz_path)
    return [str(c) for c in d["classes"]] if "classes" in d.files else list(CLASSES)


# ------------------------------------------------------------------ modelo
class SeqClassifier(nn.Module):
    """Clasificador secuencial. cell in {'rnn','lstm','gru'}; usa el ultimo estado oculto."""

    def __init__(self, cell="lstm", input_size=1, hidden=64, layers=2, n_classes=len(CLASSES), dropout=0.3):
        super().__init__()
        cls = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}[cell]
        self.cell = cell
        self.rnn = cls(input_size, hidden, num_layers=layers, batch_first=True,
                       dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, n_classes))

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(out[:, -1, :])


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ------------------------------------------------------------------ entrenamiento
@torch.no_grad()
def predict(model, X, device, bs=1024):
    model.eval()
    preds = []
    for i in range(0, len(X), bs):
        preds.append(model(X[i:i + bs].to(device)).argmax(1).cpu())
    return torch.cat(preds).numpy()


def evaluate(model, X, y, device, n_classes=len(CLASSES)):
    p = predict(model, X, device)
    y = y.numpy()
    labels = list(range(n_classes))
    return {
        "acc": float(accuracy_score(y, p)),
        "macro_f1": float(f1_score(y, p, average="macro", labels=labels, zero_division=0)),
        "f1_por_clase": f1_score(y, p, average=None, labels=labels, zero_division=0).tolist(),
        "recall_por_clase": recall_score(y, p, average=None, labels=labels, zero_division=0).tolist(),
    }


def train_model(cell, data, epochs=15, batch_size=256, lr=2e-3, hidden=64, layers=2,
                device=None, ckpt_path=None, scaler_path_info=None, verbose=True,
                weight_power=0.5, seed=SEED, n_classes=len(CLASSES)):
    """Entrena un modelo y devuelve (model, history, test_metrics, resumen).

    Selecciona el mejor epoch por macro-F1 en VALIDACION; el test se evalua una sola vez al final.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(seed)
    Xtr, ytr = data["train"]
    Xva, yva = data["val"]
    Xte, yte = data["test"]

    model = SeqClassifier(cell, hidden=hidden, layers=layers, n_classes=n_classes).to(device)
    # Pesos de clase (raiz inversa de la frecuencia) calculados SOLO con train
    freq = torch.bincount(ytr, minlength=n_classes).float().clamp(min=1)
    w = freq.pow(-weight_power)          # 0.5 = raiz inversa (por defecto); 1.0 = inversa de la frecuencia
    w = (w / w.sum() * n_classes).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    g = torch.Generator().manual_seed(seed)
    hist = {"train_loss": [], "val_loss": [], "val_macro_f1": [], "val_acc": [], "epoch_time_s": []}
    best_f1, best_state = -1.0, None

    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        perm = torch.randperm(len(Xtr), generator=g)
        tot, n = 0.0, 0
        for i in range(0, len(perm), batch_size):
            idx = perm[i:i + batch_size]
            xb, yb = Xtr[idx].to(device), ytr[idx].to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(idx)
            n += len(idx)
        # validacion
        model.eval()
        with torch.no_grad():
            vl = 0.0
            for i in range(0, len(Xva), 1024):
                xb, yb = Xva[i:i + 1024].to(device), yva[i:i + 1024].to(device)
                vl += loss_fn(model(xb), yb).item() * len(xb)
        vm = evaluate(model, Xva, yva, device, n_classes)
        hist["train_loss"].append(tot / n)
        hist["val_loss"].append(vl / len(Xva))
        hist["val_macro_f1"].append(vm["macro_f1"])
        hist["val_acc"].append(vm["acc"])
        hist["epoch_time_s"].append(time.time() - t0)
        if vm["macro_f1"] > best_f1:
            best_f1 = vm["macro_f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if verbose:
            print(f"[{cell}] ep {ep:02d} loss {hist['train_loss'][-1]:.4f} "
                  f"val_loss {hist['val_loss'][-1]:.4f} val_macroF1 {vm['macro_f1']:.4f} "
                  f"({hist['epoch_time_s'][-1]:.1f}s)")

    model.load_state_dict(best_state)
    test_m = evaluate(model, Xte, yte, device, n_classes)
    val_m = evaluate(model, Xva, yva, device, n_classes)
    n_pred = int(len(np.unique(predict(model, Xva, device))))
    if n_pred < 2:
        print(f"AVISO [{cell}]: el modelo colapso a UNA sola clase en validacion (no aprendio). "
              f"Sube lr (p. ej. 5e-3), aumenta epochs o usa hidden=128 y vuelve a entrenar; si es la RNN simple, "
              f"es un resultado esperable y se puede documentar como limitacion (gradiente que se desvanece).")
    summary = {
        "modelo": cell.upper(), "params": count_params(model),
        "t_epoca_s": float(np.mean(hist["epoch_time_s"])),
        "t_total_s": float(np.sum(hist["epoch_time_s"])),
        "pct_params_entrenables": 100.0 * count_params(model) / max(1, sum(p.numel() for p in model.parameters())),
        "val_macro_f1": val_m["macro_f1"], "val_acc": val_m["acc"],
        "test_macro_f1": test_m["macro_f1"], "test_acc": test_m["acc"],
        "clases_predichas_val": n_pred,
    }
    if ckpt_path:
        os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
        torch.save({"state_dict": best_state, "cell": cell, "hidden": hidden, "layers": layers,
                    "classes": CLASSES[:n_classes], "scaler": scaler_path_info, "test_metrics": test_m}, ckpt_path)
    return model, hist, test_m, summary


def plot_curves(histories, out_png):
    """histories: dict cell -> hist. Guarda loss de train/val y macro-F1 de val."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for cell, h in histories.items():
        e = range(1, len(h["train_loss"]) + 1)
        ax[0].plot(e, h["train_loss"], label=cell.upper())
        ax[1].plot(e, h["val_loss"], label=cell.upper())
        ax[2].plot(e, h["val_macro_f1"], label=cell.upper())
    for a, t in zip(ax, ["Loss de entrenamiento", "Loss de validacion", "Macro-F1 de validacion"]):
        a.set_title(t)
        a.set_xlabel("Epoca")
        a.grid(alpha=.3)
        a.legend()
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    plt.savefig(out_png, dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------ servicio (contrato con el orquestador)
_MODEL_CACHE = {}


def _project_root():
    # backend/services/ud9_sequences.py -> raiz = 2 niveles arriba
    return Path(__file__).resolve().parents[2]


def load_checkpoint(arch="GRU", ckpt_dir=None, device="cpu"):
    """Carga models/ud9_<arch>.pt (con su scaler y clases) y lo deja en eval(). Usa cache."""
    arch_l = arch.lower()
    ckpt_dir = Path(ckpt_dir) if ckpt_dir else _project_root() / "models"
    path = ckpt_dir / f"ud9_{arch_l}.pt"
    key = (str(path), device)
    if key not in _MODEL_CACHE:
        if not path.exists():
            raise FileNotFoundError(f"No existe el checkpoint {path}. Entrene UD9 primero (experiments/ud9_secuencias.ipynb).")
        ck = torch.load(path, map_location=device, weights_only=True)
        model = SeqClassifier(ck["cell"], hidden=ck["hidden"], layers=ck["layers"], n_classes=len(ck["classes"]))
        model.load_state_dict(ck["state_dict"])
        model.to(device).eval()
        _MODEL_CACHE[key] = (model, ck)
    return _MODEL_CACHE[key]


@torch.no_grad()
def run_ud9_seq(seq_window=None, arch="GRU", ckpt_dir=None, device="cpu"):
    """Servicio UD9: clasifica UN latido ECG y devuelve un DTO limpio (JSON-serializable).

    seq_window: latido crudo en mV (sin normalizar), array de forma (187,) o (187, 1).
                El scaler guardado en el checkpoint (ajustado solo con train) se aplica aqui dentro.
    riesgo_secuencial = 1 - P(clase N): probabilidad de que el latido NO sea normal (entra a la fusion tardia).
    """
    arch = arch.upper()
    if seq_window is None:
        return {"unidad": "UD9", "arquitectura": arch, "estado": "sin_entrada",
                "riesgo_secuencial": 0.0, "clase_pred": None, "probabilidades": {}}
    model, ck = load_checkpoint(arch, ckpt_dir, device)
    x = np.asarray(seq_window, dtype=np.float32).reshape(-1)
    x = (x - ck["scaler"]["mean"]) / ck["scaler"]["std"]
    xt = torch.tensor(x, dtype=torch.float32, device=device).view(1, -1, 1)
    probs = torch.softmax(model(xt), dim=1)[0].cpu().numpy()
    classes = ck["classes"]
    return {
        "unidad": "UD9",
        "arquitectura": arch,
        "estado": "OK",
        "clase_pred": classes[int(probs.argmax())],
        "probabilidades": {c: round(float(p), 4) for c, p in zip(classes, probs)},
        "riesgo_secuencial": round(float(1.0 - probs[classes.index("N")]), 4),
    }


# ------------------------------------------------------------------ experimento completo (python -m backend.services.ud9_sequences)
def plot_confusions(matrices, out_png):
    """matrices: dict cell -> matriz de confusion (filas = clase real, columnas = prediccion)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay
    fig, ax = plt.subplots(1, len(matrices), figsize=(5.3 * len(matrices), 4.5))
    ax = np.atleast_1d(ax)
    for a, (cell, cm) in zip(ax, matrices.items()):
        ConfusionMatrixDisplay(np.array(cm), display_labels=CLASSES[:len(cm)]).plot(ax=a, colorbar=False, cmap="Blues")
        a.set_title(cell.upper())
    plt.tight_layout()
    os.makedirs(os.path.dirname(str(out_png)), exist_ok=True)
    plt.savefig(out_png, dpi=150)
    plt.close(fig)


def run_experiments(epochs=20, lr=2e-3, npz_path=None, cells=("rnn", "lstm", "gru")):
    """Entrena RNN, LSTM y GRU, guarda checkpoints y artefactos y actualiza los registros del proyecto.

    Escribe en models/: ud9_<celda>.pt y las entradas de models/manifest_models.json.
    Escribe en experiments/: ud9_resultados.csv, ud9_f1_por_clase.csv, ud9_curvas.png, ud9_confusion.png,
    ud9_matrices_confusion.json, ud9_historial.json, ud9_auditoria_splits.json, ud9_ablation_rows.csv y
    actualiza SOLO las filas UD9 de experiments/ablation_summary.csv.
    """
    import pandas as pd
    from sklearn.metrics import confusion_matrix

    from backend.services.common import ABLATION_COLS, register_checkpoint, upsert_ablation

    root = _project_root()
    exp = root / "experiments"
    exp.mkdir(exist_ok=True)
    npz_path = Path(npz_path) if npz_path else root / "data" / "ecg" / "mitbih_beats_187.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"No existe {npz_path}. Genere los datos primero: python data/get_data.py")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Dispositivo: {device}")

    recs = audit_no_leakage(npz_path)               # lanza AssertionError si hay fuga
    crono = "pos_train" in np.load(npz_path).files
    (exp / "ud9_auditoria_splits.json").write_text(
        json.dumps({"criterio": "cronologico 70/15/15 dentro de cada registro" if crono else "por paciente",
                    "registros_por_split": recs, "mismo_paciente": SAME_PATIENT, "fuga": False}, indent=2),
        encoding="utf-8")
    print("Auditoria:", "orden cronologico correcto" if crono else "sin pacientes compartidos",
          {k: len(v) for k, v in recs.items()}, "registros por split")
    classes = npz_classes(npz_path)
    nc = len(classes)

    data, scaler = load_ecg(npz_path)
    histories, tests, summaries, mats, rows = {}, {}, [], {}, []
    Xte, yte = data["test"]
    for cell in cells:
        ckpt = root / "models" / f"ud9_{cell}.pt"
        model, hist, tm, summ = train_model(cell, data, epochs=epochs, lr=lr, device=device,
                                            ckpt_path=str(ckpt), scaler_path_info=scaler, n_classes=nc)
        histories[cell], tests[cell] = hist, tm
        summaries.append(summ)
        mats[cell] = confusion_matrix(yte.numpy(), predict(model, Xte, device),
                                      labels=list(range(nc))).tolist()
        register_checkpoint(f"ud9_{cell}", str(ckpt.relative_to(root)), "UD9",
                            f"{cell.upper()} de 2 capas (hidden 64) sobre latidos ECG de 187 muestras, {nc} clases AAMI; "
                            f"el scaler (ajustado solo con train) va dentro del checkpoint",
                            {"macro_f1": round(summ["test_macro_f1"], 4), "acc": round(summ["test_acc"], 4)})
        rows.append(["UD9_Secuencias", summ["modelo"], summ["params"], round(summ["pct_params_entrenables"], 2),
                     round(summ["t_total_s"], 1), "Macro_F1_Test", round(summ["test_macro_f1"], 4)])

    pd.DataFrame(summaries).round(4).to_csv(exp / "ud9_resultados.csv", index=False)
    pc = pd.DataFrame({c.upper(): tests[c]["f1_por_clase"] for c in tests}, index=classes).round(3)
    pc.index.name = "F1 por clase (test)"
    pc.to_csv(exp / "ud9_f1_por_clase.csv")
    pd.DataFrame(rows, columns=ABLATION_COLS).to_csv(exp / "ud9_ablation_rows.csv", index=False)
    upsert_ablation(rows, ["UD9_Secuencias"])
    plot_curves(histories, str(exp / "ud9_curvas.png"))
    plot_confusions(mats, exp / "ud9_confusion.png")
    (exp / "ud9_matrices_confusion.json").write_text(json.dumps(mats, indent=2), encoding="utf-8")
    (exp / "ud9_historial.json").write_text(json.dumps(histories, indent=2), encoding="utf-8")
    print(pd.DataFrame(summaries).round(4).to_string(index=False))
    print(pc.to_string())
    print("\nListo. Archivos en experiments/ (ud9_*) y models/ (ud9_*.pt, manifest_models.json).")
    return pd.DataFrame(summaries)


def run_minoritarias(epochs=20, lr=2e-3, npz_path=None, cells=("lstm", "gru"), powers=(0.5, 1.0), seeds=(42, 43, 44)):
    """Evalua si pesos de clase mas fuertes mejoran S y F. NO toca checkpoints ni ablation_summary.csv.

    Compara weight_power 0.5 (raiz inversa, el modelo base) contra 1.0 (inversa de la frecuencia) con varias
    semillas y guarda media y desviacion estandar en experiments/ud9_minoritarias.csv. El test se mira solo
    para reportar; la eleccion del metodo no se hace con el.
    """
    import pandas as pd

    root = _project_root()
    exp = root / "experiments"
    exp.mkdir(exist_ok=True)
    npz_path = Path(npz_path) if npz_path else root / "data" / "ecg" / "mitbih_beats_187.npz"
    audit_no_leakage(npz_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data, scaler = load_ecg(npz_path)
    nc = len(npz_classes(npz_path))
    filas = []
    for cell in cells:
        for pw in powers:
            for sd in seeds:
                _, _, tm, summ = train_model(cell, data, epochs=epochs, lr=lr, device=device,
                                             weight_power=pw, seed=sd, verbose=False, n_classes=nc)
                filas.append({"modelo": cell.upper(), "peso_potencia": pw, "semilla": sd,
                              "val_macro_f1": summ["val_macro_f1"], "test_macro_f1": tm["macro_f1"],
                              "f1_S": tm["f1_por_clase"][1], "f1_V": tm["f1_por_clase"][2],
                              "f1_F": tm["f1_por_clase"][3],
                              "recall_S": tm["recall_por_clase"][1], "recall_F": tm["recall_por_clase"][3]})
                print(f"{cell.upper()} potencia={pw} semilla={sd}: test macroF1 {tm['macro_f1']:.4f} "
                      f"recall S {tm['recall_por_clase'][1]:.3f} recall F {tm['recall_por_clase'][3]:.3f}")
    df = pd.DataFrame(filas)
    df.to_csv(exp / "ud9_minoritarias_por_semilla.csv", index=False)
    cols = ["val_macro_f1", "test_macro_f1", "f1_S", "f1_V", "f1_F", "recall_S", "recall_F"]
    res = df.groupby(["modelo", "peso_potencia"])[cols].agg(["mean", "std"]).round(3)
    res.columns = [f"{a}_{b}" for a, b in res.columns]
    res.reset_index().to_csv(exp / "ud9_minoritarias.csv", index=False)
    print(res.to_string())
    return res


def run_control_paciente(epochs=20, lr=2e-3, npz_path=None, cells=("rnn", "lstm", "gru")):
    """Control de generalizacion a pacientes NUEVOS (4 clases, split por registro).

    La particion cronologica pone latidos del mismo paciente en train y test; este control mide cuanto cae el
    desempeno cuando el paciente de prueba nunca se vio. NO guarda checkpoints ni toca ablation_summary.csv:
    solo escribe experiments/ud9_control_paciente.csv y ud9_control_paciente_f1.csv.
    """
    import pandas as pd

    root = _project_root()
    exp = root / "experiments"
    exp.mkdir(exist_ok=True)
    npz_path = Path(npz_path) if npz_path else root / "data" / "ecg" / "mitbih_beats_187_paciente.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"No existe {npz_path}. Genere los datos primero: python data/get_data.py")
    audit_no_leakage(npz_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data, scaler = load_ecg(npz_path)
    classes = npz_classes(npz_path)
    nc = len(classes)
    filas, f1s = [], {}
    for cell in cells:
        _, _, tm, summ = train_model(cell, data, epochs=epochs, lr=lr, device=device, n_classes=nc, verbose=False)
        filas.append({k: summ[k] for k in ["modelo", "params", "t_total_s", "val_macro_f1", "test_macro_f1", "test_acc"]})
        f1s[cell.upper()] = tm["f1_por_clase"]
        print(f"{cell.upper()} (por paciente): val macroF1 {summ['val_macro_f1']:.4f} test macroF1 {summ['test_macro_f1']:.4f}")
    pd.DataFrame(filas).round(4).to_csv(exp / "ud9_control_paciente.csv", index=False)
    pc = pd.DataFrame(f1s, index=classes).round(3)
    pc.index.name = "F1 por clase (test, por paciente)"
    pc.to_csv(exp / "ud9_control_paciente_f1.csv")
    print(pd.DataFrame(filas).round(4).to_string(index=False))
    print(pc.to_string())
    return pd.DataFrame(filas)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="UD9: RNN vs LSTM vs GRU sobre latidos ECG (MIT-BIH)")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--npz", default=None, help="ruta de mitbih_beats_187.npz (por defecto data/ecg/)")
    ap.add_argument("--minoritarias", action="store_true",
                    help="en vez del entrenamiento base, compara pesos de clase 0.5 vs 1.0 con 3 semillas (LSTM y GRU)")
    ap.add_argument("--control-paciente", action="store_true",
                    help="control: entrena con el split por paciente (4 clases) para medir la generalizacion a pacientes nuevos")
    args = ap.parse_args()
    if args.control_paciente:
        run_control_paciente(epochs=args.epochs, lr=args.lr, npz_path=args.npz)
    elif args.minoritarias:
        run_minoritarias(epochs=args.epochs, lr=args.lr, npz_path=args.npz)
    else:
        run_experiments(epochs=args.epochs, lr=args.lr, npz_path=args.npz)
