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
CLASSES = ["N", "S", "V", "F"]   # 4 clases AAMI (la Q se descarto en get_data.py del Hito 1)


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


def audit_no_leakage(npz_path):
    """Verifica que ningun registro (paciente) este en mas de un split. Lanza AssertionError si hay fuga."""
    d = np.load(npz_path)
    r = {s: set(np.unique(d[f"rec_{s}"]).tolist()) for s in ["train", "val", "test"]}
    assert not (r["train"] & r["val"]), "Fuga train/val"
    assert not (r["train"] & r["test"]), "Fuga train/test"
    assert not (r["val"] & r["test"]), "Fuga val/test"
    return {s: sorted(v) for s, v in r.items()}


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


def evaluate(model, X, y, device):
    p = predict(model, X, device)
    y = y.numpy()
    labels = list(range(len(CLASSES)))
    return {
        "acc": float(accuracy_score(y, p)),
        "macro_f1": float(f1_score(y, p, average="macro", labels=labels, zero_division=0)),
        "f1_por_clase": f1_score(y, p, average=None, labels=labels, zero_division=0).tolist(),
        "recall_por_clase": recall_score(y, p, average=None, labels=labels, zero_division=0).tolist(),
    }


def train_model(cell, data, epochs=15, batch_size=256, lr=2e-3, hidden=64, layers=2,
                device=None, ckpt_path=None, scaler_path_info=None, verbose=True):
    """Entrena un modelo y devuelve (model, history, test_metrics, resumen).

    Selecciona el mejor epoch por macro-F1 en VALIDACION; el test se evalua una sola vez al final.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(SEED)
    Xtr, ytr = data["train"]
    Xva, yva = data["val"]
    Xte, yte = data["test"]

    model = SeqClassifier(cell, hidden=hidden, layers=layers, n_classes=len(CLASSES)).to(device)
    # Pesos de clase (raiz inversa de la frecuencia) calculados SOLO con train
    freq = torch.bincount(ytr, minlength=len(CLASSES)).float().clamp(min=1)
    w = (1.0 / freq.sqrt())
    w = (w / w.sum() * len(CLASSES)).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    g = torch.Generator().manual_seed(SEED)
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
        vm = evaluate(model, Xva, yva, device)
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
    test_m = evaluate(model, Xte, yte, device)
    val_m = evaluate(model, Xva, yva, device)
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
                    "classes": CLASSES, "scaler": scaler_path_info, "test_metrics": test_m}, ckpt_path)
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
