"""backend/services/ud7_transfer_lora.py - Capa 2 (Logica DL), UD7: Transfer Learning + PEFT/LoRA.

Backbone preentrenado en ImageNet: ViT-Tiny de timm (vit_tiny_patch16_224, 5.5 M de parametros),
ajustado a PneumoniaMNIST (normal vs. neumonia, splits oficiales). Se comparan 3 estrategias:

  1. linear_probe : backbone congelado, solo se entrena la cabeza (transfer learning basico).
  2. full_ft      : fine-tuning completo con DESCONGELACION GRADUAL
                    (epoca 1 solo cabeza -> epoca 2 + ultimos 4 bloques -> epoca 3 en adelante todo el modelo).
  3. lora         : backbone congelado + adaptadores LoRA (rango r) en las capas qkv y proj de la atencion.
                    Solo se entrenan las matrices A y B de LoRA y la cabeza.

Para cada estrategia se mide % de parametros entrenables, tiempo por epoca, Recall de neumonia y Macro-F1.

Contrato con el orquestador (RNAPBackendService):
    run_ud7_transfer(image, mode='lora') -> dict (DTO) con 'prob_neumonia' en [0, 1].

Uso (desde la raiz del proyecto):  python -m backend.services.ud7_transfer_lora --epochs 8
"""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score

from backend.services.common import (IMG_CLASSES, SEED, get_device, image_to_tensor,
                                     project_root, set_seed, upsert_ablation)
from backend.services.ud7_integrity import (dataset_fingerprint, verify_checkpoint,
    load_pneumonia, register_checkpoint, audit_image_splits, audit_report, METHOD)


BACKBONE = "vit_tiny_patch16_224"
INPUT_SIZE = 112                 # las imagenes de 64x64 se reescalan a 112x112 (7x7 parches de 16 px)
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
MODES = ["linear_probe", "full_ft", "lora"]
MODE_NAMES = {"linear_probe": "ViT_Linear_Probe", "full_ft": "ViT_Full_FT_Gradual", "lora": "ViT_LoRA"}


# ------------------------------------------------------------------ LoRA
class LoRALinear(nn.Module):
    """W x + (alpha/r) * B A x, con W congelada. B empieza en cero: al inicio el modelo es igual al preentrenado."""

    def __init__(self, base: nn.Linear, r=8, alpha=16.0, dropout=0.05):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.r = r
        self.scale = alpha / r
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.base(x) + (self.drop(x) @ self.lora_A.T @ self.lora_B.T) * self.scale


def inject_lora(model, r=8, alpha=16.0, targets=("attn.qkv", "attn.proj")):
    """Reemplaza las capas lineales de atencion por LoRALinear. Devuelve cuantas capas se adaptaron."""
    n = 0
    for name, module in list(model.named_modules()):
        for t in targets:
            if name.endswith(t) and isinstance(module, nn.Linear):
                parent_name, child = name.rsplit(".", 1)
                setattr(model.get_submodule(parent_name), child, LoRALinear(module, r=r, alpha=alpha))
                n += 1
    return n


def count_params(model):
    tot = sum(p.numel() for p in model.parameters())
    trn = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return tot, trn, 100.0 * trn / max(1, tot)


# ------------------------------------------------------------------ modelo
def build_model(mode, pretrained=True, r=8, alpha=16.0):
    import timm

    model = timm.create_model(BACKBONE, pretrained=pretrained, num_classes=len(IMG_CLASSES), img_size=INPUT_SIZE)
    if mode == "lora":
        for p in model.parameters():
            p.requires_grad = False
        inject_lora(model, r=r, alpha=alpha)
        for p in model.head.parameters():
            p.requires_grad = True
    elif mode == "linear_probe":
        for p in model.parameters():
            p.requires_grad = False
        for p in model.head.parameters():
            p.requires_grad = True
    return model


def set_unfreeze_stage(model, epoch):
    """Descongelacion gradual para full_ft: ep1 cabeza, ep2 + ultimos 4 bloques y norm, ep>=3 todo."""
    if epoch == 1:
        for p in model.parameters():
            p.requires_grad = False
        for p in model.head.parameters():
            p.requires_grad = True
        return "cabeza"
    if epoch == 2:
        for blk in model.blocks[-4:]:
            for p in blk.parameters():
                p.requires_grad = True
        for p in model.norm.parameters():
            p.requires_grad = True
        return "cabeza + 4 ultimos bloques"
    for p in model.parameters():
        p.requires_grad = True
    return "todo el modelo"


def prep(x, device):
    """[N,1,64,64] en [0,1] -> [N,3,112,112] normalizado como ImageNet."""
    x = x.to(device)
    x = F.interpolate(x, size=(INPUT_SIZE, INPUT_SIZE), mode="bilinear", align_corners=False)
    x = x.repeat(1, 3, 1, 1)
    return (x - IMAGENET_MEAN.to(device)) / IMAGENET_STD.to(device)


def augment(x):
    """Augmentation SOLO para train (despues del split): pequeno desplazamiento aleatorio de hasta 4 px."""
    pad = F.pad(x, (4, 4, 4, 4), mode="reflect")
    i, j = np.random.randint(0, 9, size=2)
    return pad[:, :, i:i + x.shape[2], j:j + x.shape[3]]


# ------------------------------------------------------------------ evaluacion
@torch.no_grad()
def predict_proba(model, X, device, bs=256):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        out.append(torch.softmax(model(prep(X[i:i + bs], device)), 1).cpu())
    return torch.cat(out).numpy()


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
def train_mode(mode, data, epochs=8, batch_size=64, lr=None, device=None, verbose=True):
    """Entrena una estrategia. Elige el mejor epoch por Macro-F1 en VALIDACION; test se evalua una sola vez."""
    if epochs < 1 or (mode == "full_ft" and epochs < 3):
        raise ValueError("Fine-Tuning gradual requiere al menos tres epocas")
    device = device or get_device()
    set_seed(SEED)
    model = build_model(mode).to(device)
    Xtr, ytr = data["train"]
    Xva, yva = data["val"]
    Xte, yte = data["test"]

    # Pesos de clase calculados SOLO con train (raiz inversa de la frecuencia)
    freq = torch.bincount(ytr, minlength=2).float()
    w = 1.0 / freq.sqrt()
    loss_fn = nn.CrossEntropyLoss(weight=(w / w.sum() * 2).to(device))

    if mode == "full_ft":
        head_ids = {id(p) for p in model.head.parameters()}
        groups = [{"params": [p for p in model.parameters() if id(p) not in head_ids], "lr": lr or 1e-4},
                  {"params": list(model.head.parameters()), "lr": 1e-3}]
    else:
        groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": lr or 1e-3}]
    opt = torch.optim.AdamW(groups, weight_decay=0.01)

    hist = {"train_loss": [], "val_loss": [], "val_macro_f1": [], "val_recall_neumonia": [], "epoch_time_s": []}
    best_f1, best_state, best_ep = -1.0, None, 0
    g = torch.Generator().manual_seed(SEED)
    for ep in range(1, epochs + 1):
        stage = set_unfreeze_stage(model, ep) if mode == "full_ft" else None
        t0 = time.time()
        model.train()
        perm = torch.randperm(len(Xtr), generator=g)
        tot, n = 0.0, 0
        for i in range(0, len(perm), batch_size):
            idx = perm[i:i + batch_size]
            xb, yb = augment(Xtr[idx]), ytr[idx].to(device)
            opt.zero_grad()
            loss = loss_fn(model(prep(xb, device)), yb)
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
            n += len(idx)
        if device == "cuda":
            torch.cuda.synchronize()
        ep_time = time.time() - t0
        model.eval()
        with torch.no_grad():
            vl = sum(loss_fn(model(prep(Xva[i:i + 256], device)), yva[i:i + 256].to(device)).item() * len(Xva[i:i + 256])
                     for i in range(0, len(Xva), 256)) / len(Xva)
        vm = evaluate(model, Xva, yva, device)
        hist["train_loss"].append(tot / n)
        hist["val_loss"].append(vl)
        hist["val_macro_f1"].append(vm["macro_f1"])
        hist["val_recall_neumonia"].append(vm["recall_neumonia"])
        hist["epoch_time_s"].append(ep_time)
        if vm["macro_f1"] > best_f1:
            best_f1, best_ep = vm["macro_f1"], ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if verbose:
            extra = f" [{stage}]" if stage else ""
            print(f"[UD7 {mode}] ep {ep:02d}{extra} loss {tot / n:.4f} val_loss {vl:.4f} "
                  f"val_macroF1 {vm['macro_f1']:.4f} val_recall_neu {vm['recall_neumonia']:.4f} ({ep_time:.1f}s)")

    model.load_state_dict(best_state)
    tot_p, trn_p, pct = count_params(model)   # en full_ft, al final todo el modelo es entrenable
    test_m = evaluate(model, Xte, yte, device)
    summary = {
        "modo": mode, "modelo": MODE_NAMES[mode], "mejor_epoca": best_ep,
        "params_totales": tot_p, "params_entrenables": trn_p, "pct_params_entrenables": round(pct, 3),
        "t_epoca_s": round(float(np.mean(hist["epoch_time_s"])), 2),
        "t_total_s": round(float(np.sum(hist["epoch_time_s"])), 2),
        "val_macro_f1": round(best_f1, 4),
        "test_acc": round(test_m["acc"], 4), "test_macro_f1": round(test_m["macro_f1"], 4),
        "test_recall_neumonia": round(test_m["recall_neumonia"], 4),
        "test_recall_normal": round(test_m["recall_normal"], 4),
    }
    return model, hist, test_m, summary


def frozen_backbone_sha256(model, mode):
    """Huella de los pesos congelados que NO viajan en los adaptadores LoRA."""
    h = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        if name.startswith("head.") or (mode == "lora" and "lora_" in name):
            continue
        h.update(name.encode())
        h.update(str(value.dtype).encode())
        h.update(str(tuple(value.shape)).encode())
        h.update(value.detach().cpu().contiguous().view(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def save_checkpoint(model, mode, test_m, ckpt_dir=None):
    """full_ft guarda el modelo completo; lora guarda SOLO adaptadores + cabeza; linear_probe solo la cabeza."""
    ckpt_dir = Path(ckpt_dir) if ckpt_dir else project_root() / "models"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    sd = model.state_dict()
    if mode == "lora":
        sd = {k: v for k, v in sd.items() if "lora_" in k or k.startswith("head.")}
    elif mode == "linear_probe":
        sd = {k: v for k, v in sd.items() if k.startswith("head.")}
    path = ckpt_dir / f"ud7_{mode}.pt"
    torch.save({"state_dict": sd, "mode": mode, "backbone": BACKBONE, "input_size": INPUT_SIZE,
                "classes": IMG_CLASSES, "lora_r": 8, "lora_alpha": 16.0, "test_metrics": test_m, "dataset_sha256": dataset_fingerprint("UD7"), "dataset_fingerprint_method": METHOD,
                "frozen_backbone_sha256": frozen_backbone_sha256(model, mode) if mode != "full_ft" else None}, path)
    return path


# ------------------------------------------------------------------ graficas
def plot_curves(histories, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for mode, h in histories.items():
        e = range(1, len(h["train_loss"]) + 1)
        ax[0].plot(e, h["train_loss"], marker="o", label=MODE_NAMES[mode])
        ax[1].plot(e, h["val_loss"], marker="o", label=MODE_NAMES[mode])
        ax[2].plot(e, h["val_macro_f1"], marker="o", label=MODE_NAMES[mode])
    for a, t in zip(ax, ["Loss de entrenamiento", "Loss de validacion", "Macro-F1 de validacion"]):
        a.set_title(t)
        a.set_xlabel("Epoca")
        a.grid(alpha=.3)
        a.legend()
    fig.suptitle("UD7 - ViT-Tiny preentrenado en PneumoniaMNIST")
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close(fig)


def plot_confusions(results, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, len(results), figsize=(4.5 * len(results), 4))
    ax = np.atleast_1d(ax)
    for a, (mode, tm) in zip(ax, results.items()):
        cm = np.array(tm["confusion"])
        a.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                a.text(j, i, cm[i, j], ha="center", va="center", color="black", fontsize=12)
        a.set_xticks([0, 1], IMG_CLASSES)
        a.set_yticks([0, 1], IMG_CLASSES)
        a.set_xlabel("Prediccion")
        a.set_ylabel("Real")
        a.set_title(f"{MODE_NAMES[mode]}\nMacro-F1 test = {tm['macro_f1']:.3f}")
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close(fig)


def run_experiments(epochs=8, modes=MODES):
    import pandas as pd

    root = project_root()
    exp = root / "experiments"
    exp.mkdir(exist_ok=True)
    device = get_device()
    print(f"Dispositivo: {device}")
    data = load_pneumonia()
    audit = audit_report()
    print("Auditoria de splits:", json.dumps(audit))
    (exp / "ud7_auditoria_splits.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    histories, tests, rows, summaries = {}, {}, [], []
    for mode in modes:
        model, hist, test_m, summ = train_mode(mode, data, epochs=epochs, device=device)
        path = save_checkpoint(model, mode, test_m)
        summ["dataset_sha256"] = dataset_fingerprint("UD7")
        register_checkpoint(f"ud7_{mode}", str(path.relative_to(root)), "UD7",
                            f"{BACKBONE} preentrenado (ImageNet) - estrategia {mode}"
                            + (" (solo adaptadores LoRA + cabeza; requiere el backbone preentrenado de timm)" if mode == "lora" else ""),
                            {"macro_f1": summ["test_macro_f1"], "recall_neumonia": summ["test_recall_neumonia"]})
        histories[mode], tests[mode] = hist, test_m
        summaries.append(summ)
        rows.append(["UD7_PEFT" if mode == "lora" else "UD7_Transfer", summ["modelo"], summ["params_entrenables"],
                     summ["pct_params_entrenables"], summ["t_total_s"], "Macro_F1_Test", summ["test_macro_f1"]])
        print("Resumen:", summ)
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    pd.DataFrame(summaries).to_csv(exp / "ud7_resultados.csv", index=False)
    pd.DataFrame(rows, columns=["Unidad", "Modelo", "Params_Entrenables", "Pct_Params_Entrenables",
                                "Tiempo_Entreno_s", "Metrica_Test_Nombre", "Metrica_Test_Valor"]
                 ).to_csv(exp / "ud7_ablation_rows.csv", index=False)
    upsert_ablation(rows, ["UD7_Transfer", "UD7_PEFT"])
    plot_curves(histories, exp / "ud7_curvas.png")
    plot_confusions(tests, exp / "ud7_confusion.png")
    (exp / "ud7_historial.json").write_text(json.dumps(histories, indent=2), encoding="utf-8")
    import timm
    (exp / "ud7_entorno.json").write_text(json.dumps({
        "torch": str(torch.__version__), "timm": str(timm.__version__), "device": device,
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "seed": SEED, "dataset_sha256": dataset_fingerprint("UD7"),
        "backbone": BACKBONE, "input_size": INPUT_SIZE
    }, indent=2), encoding="utf-8")
    print("\nListo. Archivos en experiments/: ud7_resultados.csv, ud7_curvas.png, ud7_confusion.png")
    return pd.DataFrame(summaries)


# ------------------------------------------------------------------ servicio (contrato con el orquestador)
_CACHE = {}


def load_service_model(mode="lora", ckpt_dir=None, device="cpu"):
    ckpt_dir = Path(ckpt_dir) if ckpt_dir else project_root() / "models"
    path = ckpt_dir / f"ud7_{mode}.pt"
    key = (str(path), device)
    if key not in _CACHE:
        if not path.exists():
            raise FileNotFoundError(f"No existe {path}. Entrene UD7 primero: python -m backend.services.ud7_transfer_lora")
        ck = torch.load(path, map_location="cpu", weights_only=True)
        verify_checkpoint(ck, "UD7")
        # full_ft trae todos los pesos; lora y linear_probe necesitan el backbone preentrenado de timm
        model = build_model(mode, pretrained=(mode != "full_ft"), r=ck.get("lora_r", 8), alpha=ck.get("lora_alpha", 16.0))
        incompatible = model.load_state_dict(ck["state_dict"], strict=(mode == "full_ft"))
        if mode != "full_ft":
            expected = {k for k in model.state_dict() if k.startswith("head.") or (mode == "lora" and "lora_" in k)}
            if set(ck["state_dict"]) != expected or incompatible.unexpected_keys:
                raise RuntimeError("Checkpoint LoRA/linear probe incompleto o incompatible")
            expected_base = ck.get("frozen_backbone_sha256")
            if expected_base and frozen_backbone_sha256(model, mode) != expected_base:
                # La huella exacta de los pesos congelados cambia entre entornos (version de torch, CPU/GPU,
                # reescalado del pos_embed). No se bloquea el modelo: se avisa en el DTO para trazabilidad.
                ck["aviso_backbone"] = ("Huella del backbone distinta a la del entrenamiento (otro entorno "
                                        "torch/timm); verifique las metricas si el resultado se ve raro.")
                print("AVISO UD7:", ck["aviso_backbone"])
            if not expected_base:
                print("AVISO: checkpoint previo sin huella del backbone; reentrene para trazabilidad completa.")
        model.to(device).eval()
        _CACHE[key] = (model, ck)
    return _CACHE[key]


def gradcam_vit(model, xp, class_idx=None):
    """Grad-CAM sobre los tokens de parche del ultimo bloque del ViT. xp: [1,3,H,W] ya preprocesado.
    Devuelve un mapa [64,64] en [0,1] alineado con la imagen original."""
    store = {}

    def hook(_m, _i, out):
        store["a"] = out
        out.register_hook(lambda g: store.__setitem__("g", g))

    h = model.blocks[-1].norm1.register_forward_hook(hook)
    try:
        with torch.enable_grad():
            xp = xp.clone().requires_grad_(True)
            logits = model(xp)
            k = int(logits.argmax(1).item()) if class_idx is None else int(class_idx)
            model.zero_grad(set_to_none=True)
            logits[0, k].backward()
    finally:
        h.remove()
    npre = getattr(model, "num_prefix_tokens", 1)
    a, g = store["a"][0, npre:].detach(), store["g"][0, npre:].detach()     # [n_parches, dim]
    cam = F.relu((a * g.mean(0)).sum(-1))
    side = int(round(math.sqrt(cam.numel())))
    cam = F.interpolate(cam.view(1, 1, side, side), size=(64, 64), mode="bilinear", align_corners=False)[0, 0]
    return (cam / (cam.max() + 1e-8)).cpu().numpy()


@torch.no_grad()
def run_ud7_transfer(image=None, mode="lora", ckpt_dir=None, device="cpu", gradcam=False):
    """Servicio UD7: clasifica UNA imagen (normal / neumonia) y devuelve un DTO JSON-serializable.
    Con gradcam=True agrega 'gradcam' (mapa 64x64 en [0,1], como lista) para la clase predicha."""
    if image is None:
        return {"unidad": "UD7", "modelo": MODE_NAMES.get(mode, mode), "estado": "sin_entrada", "prob_neumonia": 0.0}
    model, ck = load_service_model(mode, ckpt_dir, device)
    x = image_to_tensor(image)
    probs = torch.softmax(model(prep(x, device)), 1)[0].cpu().numpy()
    _, trn, pct = count_params(model) if mode != "full_ft" else (0, 0, 100.0)
    extra = {}
    if gradcam:
        extra["gradcam"] = np.round(gradcam_vit(model, prep(x, device)), 3).tolist()
    return {**extra,
        "unidad": "UD7",
        "modelo": MODE_NAMES[mode],
        "estado": "OK",
        "clase_pred": IMG_CLASSES[int(probs.argmax())],
        "probabilidades": {c: round(float(p), 4) for c, p in zip(IMG_CLASSES, probs)},
        "prob_neumonia": round(float(probs[1]), 4),
        "pct_params_entrenables": round(float(pct), 3),
        **({"aviso": ck["aviso_backbone"]} if ck.get("aviso_backbone") else {}),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="UD7: Transfer Learning + LoRA sobre PneumoniaMNIST")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--modes", nargs="+", default=MODES, choices=MODES)
    args = ap.parse_args()
    print(run_experiments(epochs=args.epochs, modes=args.modes).to_string(index=False))
