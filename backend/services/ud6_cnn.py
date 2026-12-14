"""backend/services/ud6_cnn.py - Capa 2 (Logica DL), UD6: CNN desde cero + Grad-CAM.

CNN residual ligera (estilo ResNet) entrenada DESDE CERO (sin pesos preentrenados) sobre PneumoniaMNIST 64x64
(normal vs. neumonia, splits oficiales). Usa BatchNorm, Dropout y pesos de clase calculados solo con train.
Grad-CAM se calcula sobre la ultima capa convolucional para ver que zona de la radiografia usa el modelo.

Contrato con el orquestador (RNAPBackendService):
    run_ud6_cnn(image, gradcam=False) -> dict (DTO) con 'prob_neumonia' en [0, 1].

Uso (desde la raiz del proyecto):  python -m backend.services.ud6_cnn --epochs 20
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score

from backend.services.common import (IMG_CLASSES, SEED, get_device, image_to_tensor, load_pneumonia,
                                     project_root, register_checkpoint, set_seed, upsert_ablation)

MODEL_NAME = "CNN_Propia_ResNetLigera"


# ------------------------------------------------------------------ modelo
class ResBlock(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.skip = (nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))
                     if stride != 1 or cin != cout else nn.Identity())

    def forward(self, x):
        h = F.relu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        return F.relu(h + self.skip(x))


class CNNPropia(nn.Module):
    """64x64x1 -> stem 32 -> bloques residuales 32/64/128/256 -> GAP -> Dropout -> 2 clases."""

    def __init__(self, n_classes=len(IMG_CLASSES), dropout=0.3):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(1, 32, 3, 1, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU())
        self.layer1 = ResBlock(32, 32)
        self.layer2 = ResBlock(32, 64, stride=2)     # 32x32
        self.layer3 = ResBlock(64, 128, stride=2)    # 16x16
        self.layer4 = ResBlock(128, 256, stride=2)   # 8x8  <- capa objetivo de Grad-CAM
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout),
                                  nn.Linear(256, n_classes))

    def forward(self, x):
        return self.head(self.layer4(self.layer3(self.layer2(self.layer1(self.stem(x))))))


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def normalize(x):
    return (x - 0.5) / 0.5


def augment(x):
    """Augmentation SOLO en train (despues del split): desplazamiento aleatorio de hasta 4 px."""
    pad = F.pad(x, (4, 4, 4, 4), mode="reflect")
    i, j = np.random.randint(0, 9, size=2)
    return pad[:, :, i:i + x.shape[2], j:j + x.shape[3]]


# ------------------------------------------------------------------ Grad-CAM
def gradcam(model, x, class_idx=None):
    """x: [1,1,64,64] en [0,1]. Devuelve (mapa [64,64] en [0,1], clase usada)."""
    store = {}

    def hook(_m, _i, out):
        store["a"] = out
        out.register_hook(lambda g: store.__setitem__("g", g))

    model.eval()
    h = model.layer4.register_forward_hook(hook)
    try:
        with torch.enable_grad():
            logits = model(normalize(x).requires_grad_(True))
            k = int(logits.argmax(1).item()) if class_idx is None else int(class_idx)
            model.zero_grad(set_to_none=True)
            logits[0, k].backward()
    finally:
        h.remove()
    a, g = store["a"].detach(), store["g"].detach()
    cam = F.relu((g.mean(dim=(2, 3), keepdim=True) * a).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    return (cam / (cam.max() + 1e-8)).cpu().numpy(), k


# ------------------------------------------------------------------ evaluacion
@torch.no_grad()
def predict_proba(model, X, device, bs=512):
    model.eval()
    return torch.cat([torch.softmax(model(normalize(X[i:i + bs].to(device))), 1).cpu()
                      for i in range(0, len(X), bs)]).numpy()


def evaluate(model, X, y, device):
    p = predict_proba(model, X, device)
    pred = p.argmax(1)
    y = y.numpy()
    return {
        "acc": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "recall_neumonia": float(recall_score(y, pred, pos_label=1, zero_division=0)),
        "recall_normal": float(recall_score(y, pred, pos_label=0, zero_division=0)),
        "confusion": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
    }


# ------------------------------------------------------------------ entrenamiento
def train(data, epochs=20, batch_size=128, lr=1e-3, device=None, verbose=True):
    """Elige el mejor epoch por Macro-F1 en VALIDACION; test se evalua una sola vez al final."""
    device = device or get_device()
    set_seed(SEED)
    model = CNNPropia().to(device)
    Xtr, ytr = data["train"]
    Xva, yva = data["val"]
    Xte, yte = data["test"]
    freq = torch.bincount(ytr, minlength=2).float()
    w = 1.0 / freq.sqrt()
    loss_fn = nn.CrossEntropyLoss(weight=(w / w.sum() * 2).to(device))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    hist = {"train_loss": [], "val_loss": [], "val_macro_f1": [], "val_recall_neumonia": [], "epoch_time_s": []}
    best_f1, best_state, best_ep = -1.0, None, 0
    g = torch.Generator().manual_seed(SEED)
    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        perm = torch.randperm(len(Xtr), generator=g)
        tot, n = 0.0, 0
        for i in range(0, len(perm), batch_size):
            idx = perm[i:i + batch_size]
            xb, yb = normalize(augment(Xtr[idx]).to(device)), ytr[idx].to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
            n += len(idx)
        sched.step()
        if device == "cuda":
            torch.cuda.synchronize()
        ep_time = time.time() - t0
        model.eval()
        with torch.no_grad():
            vl = sum(loss_fn(model(normalize(Xva[i:i + 512].to(device))), yva[i:i + 512].to(device)).item()
                     * len(Xva[i:i + 512]) for i in range(0, len(Xva), 512)) / len(Xva)
        vm = evaluate(model, Xva, yva, device)
        for k, v in zip(hist, [tot / n, vl, vm["macro_f1"], vm["recall_neumonia"], ep_time]):
            hist[k].append(v)
        if vm["macro_f1"] > best_f1:
            best_f1, best_ep = vm["macro_f1"], ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if verbose:
            print(f"[UD6 CNN] ep {ep:02d} loss {tot / n:.4f} val_loss {vl:.4f} val_macroF1 {vm['macro_f1']:.4f} "
                  f"val_recall_neu {vm['recall_neumonia']:.4f} ({ep_time:.1f}s)")
    model.load_state_dict(best_state)
    test_m = evaluate(model, Xte, yte, device)
    summary = {
        "modelo": MODEL_NAME, "mejor_epoca": best_ep, "params_entrenables": count_params(model),
        "pct_params_entrenables": 100.0,
        "t_epoca_s": round(float(np.mean(hist["epoch_time_s"])), 2),
        "t_total_s": round(float(np.sum(hist["epoch_time_s"])), 2),
        "val_macro_f1": round(best_f1, 4),
        "test_acc": round(test_m["acc"], 4), "test_macro_f1": round(test_m["macro_f1"], 4),
        "test_recall_neumonia": round(test_m["recall_neumonia"], 4),
        "test_recall_normal": round(test_m["recall_normal"], 4),
    }
    return model, hist, test_m, summary


# ------------------------------------------------------------------ graficas
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_curves(hist, out_png):
    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    e = range(1, len(hist["train_loss"]) + 1)
    ax[0].plot(e, hist["train_loss"], marker="o", label="train")
    ax[0].plot(e, hist["val_loss"], marker="o", label="validacion")
    ax[0].set_title("Loss")
    ax[1].plot(e, hist["val_macro_f1"], marker="o", label="Macro-F1 val")
    ax[1].plot(e, hist["val_recall_neumonia"], marker="o", label="Recall neumonia val")
    ax[1].set_title("Metricas de validacion")
    for a in ax:
        a.set_xlabel("Epoca")
        a.grid(alpha=.3)
        a.legend()
    fig.suptitle("UD6 - CNN propia (ResNet ligera desde cero) en PneumoniaMNIST")
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close(fig)


def plot_confusion(test_m, out_png):
    plt = _plt()
    cm = np.array(test_m["confusion"])
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=12)
    ax.set_xticks([0, 1], IMG_CLASSES)
    ax.set_yticks([0, 1], IMG_CLASSES)
    ax.set_xlabel("Prediccion")
    ax.set_ylabel("Real")
    ax.set_title(f"UD6 CNN propia - test\nMacro-F1 = {test_m['macro_f1']:.3f}")
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close(fig)


def plot_gradcam_grid(model, X, y, device, out_png, n=8):
    plt = _plt()
    p = predict_proba(model, X, device)
    pred = p.argmax(1)
    yy = y.numpy()
    rng = np.random.RandomState(SEED)
    # mitad aciertos y mitad errores (si hay), para el analisis de fallos
    ok, bad = np.where(pred == yy)[0], np.where(pred != yy)[0]
    idx = list(rng.choice(ok, n - min(len(bad), n // 2), replace=False)) + list(rng.choice(bad, min(len(bad), n // 2), replace=False))
    fig, ax = plt.subplots(2, n, figsize=(1.9 * n, 4.2))
    for c, i in enumerate(idx):
        x = X[i:i + 1].to(device)
        cam, k = gradcam(model, x)
        ax[0, c].imshow(X[i, 0], cmap="gray")
        ax[0, c].set_title(f"real: {IMG_CLASSES[yy[i]]}", fontsize=8)
        ax[1, c].imshow(X[i, 0], cmap="gray")
        ax[1, c].imshow(cam, cmap="jet", alpha=0.45)
        ax[1, c].set_title(f"pred: {IMG_CLASSES[k]} ({'OK' if k == yy[i] else 'ERROR'})", fontsize=8,
                           color="green" if k == yy[i] else "red")
        ax[0, c].axis("off")
        ax[1, c].axis("off")
    fig.suptitle("UD6 - Grad-CAM de la CNN propia en test (aciertos y errores)")
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------ experimento completo
def run_experiments(epochs=20):
    import pandas as pd

    root = project_root()
    exp = root / "experiments"
    exp.mkdir(exist_ok=True)
    device = get_device()
    print(f"Dispositivo: {device}")
    data = load_pneumonia()
    model, hist, test_m, summ = train(data, epochs=epochs, device=device)

    path = root / "models" / "ud6_cnn.pt"
    path.parent.mkdir(exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "classes": IMG_CLASSES, "test_metrics": test_m}, path)
    register_checkpoint("ud6_cnn", str(path.relative_to(root)), "UD6",
                        "CNN residual ligera entrenada desde cero (BatchNorm + Dropout) con Grad-CAM",
                        {"macro_f1": summ["test_macro_f1"], "recall_neumonia": summ["test_recall_neumonia"]})
    row = ["UD6_Vision", MODEL_NAME, summ["params_entrenables"], 100.0, summ["t_total_s"],
           "Macro_F1_Test", summ["test_macro_f1"]]
    upsert_ablation([row], ["UD6_Vision"])
    pd.DataFrame([summ]).to_csv(exp / "ud6_resultados.csv", index=False)
    plot_curves(hist, exp / "ud6_curvas.png")
    plot_confusion(test_m, exp / "ud6_confusion.png")
    plot_gradcam_grid(model, *data["test"], device, exp / "ud6_gradcam.png")
    (exp / "ud6_historial.json").write_text(json.dumps(hist, indent=2), encoding="utf-8")
    print("\nListo. Archivos en experiments/: ud6_resultados.csv, ud6_curvas.png, ud6_confusion.png, ud6_gradcam.png")
    return pd.DataFrame([summ])


# ------------------------------------------------------------------ servicio (contrato con el orquestador)
_CACHE = {}


def load_service_model(ckpt_dir=None, device="cpu"):
    ckpt_dir = Path(ckpt_dir) if ckpt_dir else project_root() / "models"
    path = ckpt_dir / "ud6_cnn.pt"
    key = (str(path), device)
    if key not in _CACHE:
        if not path.exists():
            raise FileNotFoundError(f"No existe {path}. Entrene UD6 primero: python -m backend.services.ud6_cnn")
        ck = torch.load(path, map_location="cpu", weights_only=True)
        model = CNNPropia()
        model.load_state_dict(ck["state_dict"])
        model.to(device).eval()
        _CACHE[key] = model
    return _CACHE[key]


@torch.no_grad()
def run_ud6_cnn(image=None, gradcam_map=False, ckpt_dir=None, device=None):
    """Servicio UD6: clasifica UNA imagen con la CNN propia y devuelve un DTO JSON-serializable."""
    device = device or get_device()
    if image is None:
        return {"unidad": "UD6", "modelo": MODEL_NAME, "estado": "sin_entrada"}
    model = load_service_model(ckpt_dir, device)
    x = image_to_tensor(image).to(device)
    probs = torch.softmax(model(normalize(x)), 1)[0].cpu().numpy()
    out = {
        "unidad": "UD6",
        "modelo": MODEL_NAME,
        "estado": "OK",
        "clase_pred": IMG_CLASSES[int(probs.argmax())],
        "probabilidades": {c: round(float(p), 4) for c, p in zip(IMG_CLASSES, probs)},
        "prob_neumonia": round(float(probs[1]), 4),
    }
    if gradcam_map:
        out["gradcam"] = np.round(gradcam(model, x)[0], 3).tolist()
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="UD6: CNN propia + Grad-CAM sobre PneumoniaMNIST")
    ap.add_argument("--epochs", type=int, default=20)
    args = ap.parse_args()
    print(run_experiments(epochs=args.epochs).to_string(index=False))
