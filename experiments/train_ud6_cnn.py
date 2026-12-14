#!/usr/bin/env python
"""
experiments/train_ud6_cnn.py  --  UD6 · CNN propia desde cero sobre DermaMNIST 64x64

Entrena SkinCNN (backend/services/ud6_cnn.py) con los splits de data/ y genera todo lo que
pide el Hito 2 para UD6:
  models/ud6_cnn.pt                          checkpoint (state_dict + media/std de train + clases)
  experiments/ud6/history.csv                loss/acc/Macro-F1 por epoca
  experiments/ud6/curves.png                 curvas de entrenamiento
  experiments/ud6/confusion_matrix_test.png  matriz de confusion (test)
  experiments/ud6/classification_report_test.txt
  experiments/ud6/gradcam_correct.png        Grad-CAM, un acierto por clase
  experiments/ud6/gradcam_errors.png         Grad-CAM, errores mas confiados (casos de fallo)
  experiments/ud6/failure_candidates.csv     errores de test ordenados por confianza
  experiments/ud6/metrics_ud6.json           metricas finales (val y test)
  experiments/ud6/ud6_ablation_row.csv       fila para ablation_summary.csv

Reglas anti-leakage: media/std solo de train; augmentation solo sobre train; el mejor epoch se
elige por Macro-F1 en VALIDACION; TEST se evalua una sola vez al final.

Uso:
    python experiments/train_ud6_cnn.py --smoke      # prueba rapida (1-2 min) para verificar el pipeline
    python experiments/train_ud6_cnn.py              # entrenamiento completo (GPU de Colab: pocos minutos)
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score, recall_score)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.services.ud6_cnn import (GradCAM, SkinCNN, overlay_heatmap,  # noqa: E402
                                      short_name, to_normalized_tensor)

SEED = 42
SPLITS = ("train", "val", "test")


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# --------------------------------------------------------------------------- #
# Datos
# --------------------------------------------------------------------------- #
def load_data(npz_path: Path, labels_path: Path, smoke: bool):
    if not npz_path.exists():
        sys.exit(f"[ERROR] No existe {npz_path}. Corre primero: python get_data.py")
    z = np.load(npz_path)
    data = {s: (z[f"x_{s}"], z[f"y_{s}"].astype(np.int64)) for s in SPLITS}
    k = int(max(d[1].max() for d in data.values())) + 1
    if labels_path.exists():
        lab = json.loads(labels_path.read_text())
        names = [lab[str(i)] for i in range(k)]
    else:
        names = [f"clase_{i}" for i in range(k)]
    if smoke:  # subconjuntos chicos solo para verificar que el pipeline corre
        rng = np.random.RandomState(SEED)
        for s, n in (("train", 640), ("val", 300), ("test", 300)):
            idx = rng.choice(len(data[s][1]), size=min(n, len(data[s][1])), replace=False)
            data[s] = (data[s][0][idx], data[s][1][idx])
    return data, names


def to_u8_nchw(x: np.ndarray, device) -> torch.Tensor:
    return torch.from_numpy(x).permute(0, 3, 1, 2).contiguous().to(device)


def augment(x: torch.Tensor) -> torch.Tensor:
    """Augmentation por muestra en GPU (SOLO train): rotacion, escala, traslacion, flips, brillo."""
    b, dev = x.size(0), x.device
    ang = (torch.rand(b, device=dev) * 2 - 1) * math.radians(25)
    sc = 1.0 + (torch.rand(b, device=dev) * 2 - 1) * 0.10
    tx, ty = ((torch.rand(b, device=dev) * 2 - 1) * 0.08 for _ in range(2))
    fh = torch.where(torch.rand(b, device=dev) < 0.5, -1.0, 1.0)
    fv = torch.where(torch.rand(b, device=dev) < 0.5, -1.0, 1.0)
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([
        torch.stack([cos * fh, -sin, tx], 1),
        torch.stack([sin, cos * fv, ty], 1)], 1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="reflection", align_corners=False)
    return x + 0.1 * torch.randn(b, 1, 1, 1, device=dev)


@torch.no_grad()
def predict_all(model, x_u8, mean, std, bs: int = 512):
    model.eval()
    probs = []
    for i in range(0, len(x_u8), bs):
        probs.append(F.softmax(model(to_normalized_tensor(x_u8[i:i + bs], mean, std)), 1).cpu())
    return torch.cat(probs).numpy()


def metrics_from(y, probs, k):
    pred = probs.argmax(1)
    ce = float(-np.log(np.clip(probs[np.arange(len(y)), y], 1e-8, 1)).mean())
    return {
        "loss": ce,
        "acc": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, labels=range(k), average="macro", zero_division=0)),
        "balanced_acc": float(balanced_accuracy_score(y, pred)),
    }


# --------------------------------------------------------------------------- #
# Graficas
# --------------------------------------------------------------------------- #
def plot_curves(hist, path):
    ep = [h["epoch"] for h in hist]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(ep, [h["train_loss"] for h in hist], label="train")
    ax[0].plot(ep, [h["val_loss"] for h in hist], label="val")
    ax[0].set(xlabel="epoca", ylabel="loss", title="Perdida"); ax[0].legend(); ax[0].grid(alpha=.3)
    ax[1].plot(ep, [h["val_macro_f1"] for h in hist], label="val Macro-F1")
    ax[1].plot(ep, [h["val_acc"] for h in hist], label="val accuracy")
    ax[1].plot(ep, [h["train_acc"] for h in hist], label="train accuracy", alpha=.6)
    ax[1].set(xlabel="epoca", title="Metricas"); ax[1].legend(); ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_confusion(cm, names, path, title):
    k = len(names)
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    labels = [short_name(n) for n in names]
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(cmn, vmin=0, vmax=1, cmap="Blues")
    ax.set_xticks(range(k)); ax.set_yticks(range(k))
    ax.set_xticklabels(labels, rotation=45, ha="right"); ax.set_yticklabels(labels)
    ax.set(xlabel="prediccion", ylabel="real", title=title)
    for i in range(k):
        for j in range(k):
            ax.text(j, i, f"{cm[i, j]}\n{cmn[i, j] * 100:.0f}%", ha="center", va="center",
                    fontsize=8, color="white" if cmn[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, label="proporcion por clase real")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def gradcam_figure(idxs, x_test_u8, y, pred, conf, names, cam_fn, mean, std, device, path, title):
    if len(idxs) == 0:
        return
    xb = to_normalized_tensor(x_test_u8[idxs], mean, std)
    cams, _, _ = cam_fn(xb)
    n = len(idxs)
    fig, axes = plt.subplots(2, n, figsize=(2.2 * n, 5.0), squeeze=False)
    for j, i in enumerate(idxs):
        img = x_test_u8[i].permute(1, 2, 0).cpu().numpy()
        axes[0, j].imshow(img); axes[1, j].imshow(overlay_heatmap(img, cams[j]))
        axes[0, j].set_title(f"real: {short_name(names[y[i]])}\npred: {short_name(names[pred[i]])} "
                             f"({conf[i]:.2f})", fontsize=8)
        for r in (0, 1):
            axes[r, j].axis("off")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT / "data/images/dermamnist_64_splits.npz"))
    ap.add_argument("--labels", default=str(ROOT / "data/images/labels.json"))
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--weight-power", type=float, default=0.5,
                    help="peso de clase = (N/(K*n_c))**p ; 0 = sin pesos, 1 = inverso completo")
    ap.add_argument("--smoke", action="store_true", help="prueba rapida con pocos datos y 2 epocas")
    args = ap.parse_args()
    if args.smoke:
        args.epochs = min(args.epochs, 2)

    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tag = "ud6_smoke" if args.smoke else "ud6"
    out_dir = ROOT / "experiments" / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ROOT / "models" / ("ud6_cnn_smoke.pt" if args.smoke else "ud6_cnn.pt")
    ckpt_path.parent.mkdir(exist_ok=True)

    data, names = load_data(Path(args.data), Path(args.labels), args.smoke)
    k = len(names)
    print(f"[ud6] device={device} | clases={k} | " +
          " ".join(f"{s}={len(data[s][1])}" for s in SPLITS) + (" | SMOKE" if args.smoke else ""))

    # media/std SOLO de train
    xtr_f = data["train"][0].astype(np.float32) / 255.0
    mean, std = xtr_f.mean(axis=(0, 1, 2)).tolist(), xtr_f.std(axis=(0, 1, 2)).tolist()
    del xtr_f

    x = {s: to_u8_nchw(data[s][0], device) for s in SPLITS}
    y = {s: data[s][1] for s in SPLITS}
    y_tr_t = torch.from_numpy(y["train"]).to(device)

    # pesos de clase (dataset muy desbalanceado: nevus ~67%)
    counts = np.bincount(y["train"], minlength=k).astype(np.float64)
    w = (counts.sum() / (k * np.maximum(counts, 1))) ** args.weight_power
    w = w / w.mean()
    crit = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=device))

    arch = {"widths": [32, 64, 128, 256], "blocks": [2, 2, 2, 2], "dropout": args.dropout}
    model = SkinCNN(n_classes=k, **arch).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    n_train_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[ud6] parametros: {n_params:,} (entrenables: {n_train_params:,})")

    n = len(y["train"])
    steps = math.ceil(n / args.batch_size)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, epochs=args.epochs, steps_per_epoch=steps)
    gen = torch.Generator().manual_seed(SEED)

    hist, best_state, best_f1, best_epoch, epoch_times = [], None, -1.0, 0, []
    for ep in range(1, args.epochs + 1):
        model.train()
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        perm = torch.randperm(n, generator=gen).to(device)
        tot_loss, tot_ok, seen = 0.0, 0, 0
        for i in range(0, n, args.batch_size):
            idx = perm[i:i + args.batch_size]
            if len(idx) < 2:
                continue
            xb = augment(to_normalized_tensor(x["train"][idx], mean, std))
            yb = y_tr_t[idx]
            logits = model(xb)
            loss = crit(logits, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot_loss += loss.item() * len(idx)
            tot_ok += (logits.argmax(1) == yb).sum().item()
            seen += len(idx)
        if device.type == "cuda":
            torch.cuda.synchronize()
        epoch_times.append(time.time() - t0)

        vm = metrics_from(y["val"], predict_all(model, x["val"], mean, std), k)
        row = {"epoch": ep, "train_loss": tot_loss / seen, "train_acc": tot_ok / seen,
               "val_loss": vm["loss"], "val_acc": vm["acc"], "val_macro_f1": vm["macro_f1"],
               "val_balanced_acc": vm["balanced_acc"], "epoch_time_s": epoch_times[-1]}
        hist.append(row)
        if vm["macro_f1"] > best_f1:
            best_f1, best_epoch = vm["macro_f1"], ep
            best_state = {kk: v.detach().cpu().clone() for kk, v in model.state_dict().items()}
        print(f"  ep {ep:3d}/{args.epochs} | loss {row['train_loss']:.3f} | val loss {vm['loss']:.3f} | "
              f"val acc {vm['acc']:.3f} | val Macro-F1 {vm['macro_f1']:.3f} | {epoch_times[-1]:.1f}s")

    # ---- mejor epoca (por Macro-F1 en val) ----
    model.load_state_dict(best_state)
    print(f"[ud6] mejor epoca = {best_epoch} (val Macro-F1 = {best_f1:.3f})")

    with open(out_dir / "history.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(hist[0].keys()))
        wr.writeheader(); wr.writerows(hist)
    plot_curves(hist, out_dir / "curves.png")

    # ---- evaluacion final (TEST se toca una sola vez) ----
    p_val = predict_all(model, x["val"], mean, std)
    p_test = predict_all(model, x["test"], mean, std)
    m_val, m_test = metrics_from(y["val"], p_val, k), metrics_from(y["test"], p_test, k)
    pred_test, conf_test = p_test.argmax(1), p_test.max(1)
    cm = confusion_matrix(y["test"], pred_test, labels=range(k))
    plot_confusion(cm, names, out_dir / "confusion_matrix_test.png",
                   f"CNN propia (UD6) · test · Macro-F1 {m_test['macro_f1']:.3f}")
    np.savetxt(out_dir / "confusion_matrix_test.csv", cm, fmt="%d", delimiter=",")
    report = classification_report(y["test"], pred_test, labels=range(k),
                                   target_names=[short_name(n) for n in names], digits=3, zero_division=0)
    (out_dir / "classification_report_test.txt").write_text(report)
    recall_pc = recall_score(y["test"], pred_test, labels=range(k), average=None, zero_division=0)

    # ---- Grad-CAM + casos de fallo ----
    cam = GradCAM(model, model.layer4)
    cam_fn = lambda xb: cam(xb)  # noqa: E731
    correct = [int(np.where((y["test"] == c) & (pred_test == c))[0][0])
               for c in range(k) if ((y["test"] == c) & (pred_test == c)).any()]
    gradcam_figure(correct, x["test"], y["test"], pred_test, conf_test, names, cam_fn, mean, std, device,
                   out_dir / "gradcam_correct.png", "Grad-CAM · un acierto por clase (test)")
    wrong = np.where(pred_test != y["test"])[0]
    wrong = wrong[np.argsort(-conf_test[wrong])]
    gradcam_figure([int(i) for i in wrong[:7]], x["test"], y["test"], pred_test, conf_test, names, cam_fn,
                   mean, std, device, out_dir / "gradcam_errors.png",
                   "Grad-CAM · errores de test con mayor confianza (candidatos a casos de fallo)")
    cam.close()
    with open(out_dir / "failure_candidates.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["indice_test", "real", "prediccion", "confianza"])
        for i in wrong[:100]:
            wr.writerow([int(i), names[y["test"][i]], names[pred_test[i]], f"{conf_test[i]:.4f}"])

    # ---- guardar checkpoint, metricas y fila de ablacion ----
    t_ep = float(np.mean(epoch_times))
    mel = next((i for i, nme in enumerate(names) if short_name(nme) == "mel"), None)
    metrics = {
        "seed": SEED, "best_epoch": best_epoch, "epochs": args.epochs,
        "params_total": n_params, "params_trainable": n_train_params, "time_per_epoch_s": t_ep,
        "val": m_val, "test": m_test,
        "test_recall_per_class": {short_name(nme): float(r) for nme, r in zip(names, recall_pc)},
        "class_weights": {short_name(nme): float(wi) for nme, wi in zip(names, w)},
    }
    (out_dir / "metrics_ud6.json").write_text(json.dumps(metrics, indent=2))
    torch.save({"state_dict": best_state, "arch": arch, "mean": mean, "std": std, "class_names": names,
                "img_size": int(x["train"].shape[-1]), "metrics": metrics,
                "config": {kk: (vv if isinstance(vv, (int, float, str, bool)) else str(vv))
                           for kk, vv in vars(args).items()}, "seed": SEED}, ckpt_path)
    with open(out_dir / "ud6_ablation_row.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["unidad", "modelo", "params_totales", "params_entrenables", "pct_entrenable",
                     "tiempo_epoca_s", "val_macro_f1", "test_macro_f1", "test_acc", "test_balanced_acc",
                     "test_recall_melanoma", "seed"])
        wr.writerow(["UD6", "CNN propia (ResNet ligera, desde cero)", n_params, n_train_params,
                     f"{100 * n_train_params / n_params:.1f}", f"{t_ep:.2f}",
                     f"{m_val['macro_f1']:.4f}", f"{m_test['macro_f1']:.4f}", f"{m_test['acc']:.4f}",
                     f"{m_test['balanced_acc']:.4f}",
                     f"{recall_pc[mel]:.4f}" if mel is not None else "n/d", SEED])

    print("\n=== RESULTADOS UD6 (CNN propia) ===")
    print(f"val : acc {m_val['acc']:.3f} | Macro-F1 {m_val['macro_f1']:.3f}")
    print(f"test: acc {m_test['acc']:.3f} | Macro-F1 {m_test['macro_f1']:.3f} | balanced acc {m_test['balanced_acc']:.3f}")
    print(report)
    print(f"checkpoint: {ckpt_path.relative_to(ROOT)} ({ckpt_path.stat().st_size / 1024 ** 2:.1f} MB)")
    print(f"resultados en: {out_dir.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
