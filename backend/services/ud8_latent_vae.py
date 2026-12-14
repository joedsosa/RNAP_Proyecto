"""backend/services/ud8_latent_vae.py - Capa 2 (Logica DL), UD8: Autoencoder y VAE condicional.

Sobre PneumoniaMNIST 64x64 (splits oficiales) se entrenan dos modelos con la misma arquitectura convolucional:

  1. AE   : autoencoder determinista. Su error de reconstruccion sirve como detector de imagenes atipicas
            (fuera de distribucion): si el error supera el percentil 95 de VALIDACION, la imagen se marca como atipica.
  2. CVAE : VAE condicional (la clase entra al encoder y al decoder). Permite GENERAR radiografias sinteticas
            de una clase concreta (p. ej. la clase minoritaria 'normal') para aumentacion en el Hito 3,
            y su espacio latente se visualiza con t-SNE.

Metricas: MSE y PSNR de reconstruccion en test, KL del CVAE, umbral de atipicidad y proyeccion t-SNE.

Contrato con el orquestador (RNAPBackendService):
    run_ud8_vae(image) -> dict (DTO) con 'error_reconstruccion_mse' y 'es_atipica'.

Uso (desde la raiz del proyecto):  python -m backend.services.ud8_latent_vae --epochs 25
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from backend.services.common import (IMG_CLASSES, SEED, get_device, image_to_tensor, load_pneumonia,
                                     project_root, register_checkpoint, set_seed, upsert_ablation)

LATENT_DIM = 16
N_CLASSES = len(IMG_CLASSES)
MODEL_NAMES = {"ae": "AE_Conv", "cvae": "CVAE_Conv"}


# ------------------------------------------------------------------ modelo
def _down(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 4, 2, 1), nn.BatchNorm2d(o), nn.LeakyReLU(0.2))


def _up(i, o):
    return nn.Sequential(nn.ConvTranspose2d(i, o, 4, 2, 1), nn.BatchNorm2d(o), nn.LeakyReLU(0.2))


class ConvVAE(nn.Module):
    """64x64x1 -> 4x4x256 -> z (LATENT_DIM). variational=False => AE; conditional=True => CVAE."""

    def __init__(self, latent_dim=LATENT_DIM, variational=True, conditional=True, n_classes=N_CLASSES):
        super().__init__()
        self.variational, self.conditional, self.n_classes = variational, conditional, n_classes
        in_ch = 1 + (n_classes if conditional else 0)
        cdim = n_classes if conditional else 0
        self.enc = nn.Sequential(_down(in_ch, 32), _down(32, 64), _down(64, 128), _down(128, 256))   # 64->4
        self.fc_mu = nn.Linear(256 * 4 * 4, latent_dim)
        self.fc_logvar = nn.Linear(256 * 4 * 4, latent_dim) if variational else None
        self.fc_dec = nn.Linear(latent_dim + cdim, 256 * 4 * 4)
        self.dec = nn.Sequential(_up(256, 128), _up(128, 64), _up(64, 32),
                                 nn.ConvTranspose2d(32, 1, 4, 2, 1), nn.Sigmoid())

    def _onehot(self, y, x=None):
        oh = F.one_hot(y, self.n_classes).float()
        if x is None:
            return oh
        return oh.view(-1, self.n_classes, 1, 1).expand(-1, -1, x.shape[2], x.shape[3])

    def encode(self, x, y=None):
        if self.conditional:
            x = torch.cat([x, self._onehot(y, x)], 1)
        h = self.enc(x).flatten(1)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h) if self.variational else torch.zeros_like(mu)
        return mu, logvar

    def decode(self, z, y=None):
        if self.conditional:
            z = torch.cat([z, self._onehot(y)], 1)
        return self.dec(self.fc_dec(z).view(-1, 256, 4, 4))

    def forward(self, x, y=None):
        mu, logvar = self.encode(x, y)
        if self.variational and self.training:
            z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        else:
            z = mu
        return self.decode(z, y), mu, logvar

    @torch.no_grad()
    def generate(self, n, clase, device="cpu"):
        """Genera n imagenes sinteticas de la clase indicada (solo CVAE)."""
        z = torch.randn(n, self.fc_mu.out_features, device=device)
        y = torch.full((n,), int(clase), dtype=torch.long, device=device)
        return self.decode(z, y)


def vae_loss(recon, x, mu, logvar, beta):
    """BCE por imagen + beta * KL. Devuelve (total, rec, kl) promediados por imagen."""
    rec = F.binary_cross_entropy(recon, x, reduction="sum") / len(x)
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / len(x)
    return rec + beta * kl, rec, kl


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ------------------------------------------------------------------ evaluacion
@torch.no_grad()
def recon_errors(model, X, y, device, bs=512):
    """MSE por imagen (reconstruccion con z = mu) y latentes mu."""
    model.eval()
    errs, mus = [], []
    for i in range(0, len(X), bs):
        xb, yb = X[i:i + bs].to(device), y[i:i + bs].to(device)
        recon, mu, _ = model(xb, yb)
        errs.append(((recon - xb) ** 2).flatten(1).mean(1).cpu())
        mus.append(mu.cpu())
    return torch.cat(errs).numpy(), torch.cat(mus).numpy()


@torch.no_grad()
def eval_loss(model, X, y, device, beta, bs=512):
    model.eval()
    tot = rec = kl = 0.0
    for i in range(0, len(X), bs):
        xb, yb = X[i:i + bs].to(device), y[i:i + bs].to(device)
        r, mu, lv = model(xb, yb)
        t, a, b = vae_loss(r, xb, mu, lv, beta if model.variational else 0.0)
        tot += t.item() * len(xb)
        rec += a.item() * len(xb)
        kl += b.item() * len(xb)
    return tot / len(X), rec / len(X), kl / len(X)


# ------------------------------------------------------------------ entrenamiento
def train_model(kind, data, epochs=25, batch_size=128, lr=1e-3, device=None, verbose=True):
    """kind in {'ae','cvae'}. Elige el mejor epoch por loss de VALIDACION."""
    device = device or get_device()
    set_seed(SEED)
    model = ConvVAE(variational=(kind == "cvae"), conditional=(kind == "cvae")).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Xtr, ytr = data["train"]
    Xva, yva = data["val"]
    warmup = max(1, epochs // 3)                  # KL annealing: beta sube de 0 a 1 para estabilizar el VAE
    hist = {"train_loss": [], "val_loss": [], "val_rec": [], "val_kl": [], "beta": [], "epoch_time_s": []}
    best, best_state, best_ep = float("inf"), None, 0
    g = torch.Generator().manual_seed(SEED)
    for ep in range(1, epochs + 1):
        beta = min(1.0, ep / warmup) if kind == "cvae" else 0.0
        t0 = time.time()
        model.train()
        perm = torch.randperm(len(Xtr), generator=g)
        tot, n = 0.0, 0
        for i in range(0, len(perm), batch_size):
            idx = perm[i:i + batch_size]
            xb, yb = Xtr[idx].to(device), ytr[idx].to(device)
            opt.zero_grad()
            r, mu, lv = model(xb, yb)
            loss, _, _ = vae_loss(r, xb, mu, lv, beta)
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
            n += len(idx)
        ep_time = time.time() - t0
        # para comparar epocas se usa siempre beta = 1 en validacion (loss completa del VAE)
        vl, vr, vk = eval_loss(model, Xva, yva, device, beta=1.0)
        for k, v in zip(hist, [tot / n, vl, vr, vk, beta, ep_time]):
            hist[k].append(v)
        if ep >= warmup and vl < best:
            best, best_ep = vl, ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if verbose:
            print(f"[UD8 {kind}] ep {ep:02d} beta {beta:.2f} loss {tot / n:.2f} val_loss {vl:.2f} "
                  f"(rec {vr:.2f} + kl {vk:.2f}) ({ep_time:.1f}s)")
    model.load_state_dict(best_state)
    return model, hist, best_ep


# ------------------------------------------------------------------ graficas
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_curves(histories, out_png):
    plt = _plt()
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for kind, h in histories.items():
        e = range(1, len(h["train_loss"]) + 1)
        ax[0].plot(e, h["train_loss"], marker="o", label=MODEL_NAMES[kind])
        ax[1].plot(e, h["val_rec"], marker="o", label=MODEL_NAMES[kind])
        if kind == "cvae":
            ax[2].plot(e, h["val_kl"], marker="o", color="tab:orange", label="KL (CVAE)")
    for a, t in zip(ax, ["Loss de entrenamiento", "Reconstruccion (BCE) en validacion", "Divergencia KL en validacion"]):
        a.set_title(t)
        a.set_xlabel("Epoca")
        a.grid(alpha=.3)
        a.legend()
    fig.suptitle("UD8 - Autoencoder vs. VAE condicional en PneumoniaMNIST")
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close(fig)


@torch.no_grad()
def plot_reconstructions(models, X, y, device, out_png, n=8):
    plt = _plt()
    idx = np.random.RandomState(SEED).choice(len(X), n, replace=False)
    xb, yb = X[idx].to(device), y[idx].to(device)
    rows = [("Original", xb.cpu())]
    for kind, m in models.items():
        m.eval()
        rows.append((MODEL_NAMES[kind], m(xb, yb)[0].cpu()))
    fig, ax = plt.subplots(len(rows), n, figsize=(1.6 * n, 1.7 * len(rows)))
    for r, (name, imgs) in enumerate(rows):
        for c in range(n):
            ax[r, c].imshow(imgs[c, 0], cmap="gray", vmin=0, vmax=1)
            ax[r, c].axis("off")
            if c == 0:
                ax[r, c].set_title(name, fontsize=9, loc="left")
            if r == 0:
                ax[r, c].set_title(("Original - " if c == 0 else "") + IMG_CLASSES[int(y[idx[c]])], fontsize=8, loc="left")
    plt.suptitle("UD8 - Reconstrucciones en test")
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close(fig)


@torch.no_grad()
def plot_generated(cvae, device, out_png, n=8):
    plt = _plt()
    set_seed(SEED)
    fig, ax = plt.subplots(N_CLASSES, n, figsize=(1.6 * n, 1.8 * N_CLASSES))
    for k in range(N_CLASSES):
        imgs = cvae.generate(n, k, device).cpu()
        for c in range(n):
            ax[k, c].imshow(imgs[c, 0], cmap="gray", vmin=0, vmax=1)
            ax[k, c].axis("off")
        ax[k, 0].set_title(f"Sinteticas: {IMG_CLASSES[k]}", fontsize=9, loc="left")
    plt.suptitle("UD8 - Muestras generadas por el CVAE (base para aumentacion de la clase minoritaria)")
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close(fig)


def plot_tsne(latents, y, out_png):
    from sklearn.manifold import TSNE
    plt = _plt()
    fig, ax = plt.subplots(1, len(latents), figsize=(6 * len(latents), 5))
    ax = np.atleast_1d(ax)
    for a, (kind, z) in zip(ax, latents.items()):
        z2 = TSNE(n_components=2, random_state=SEED, init="pca", perplexity=30).fit_transform(z)
        for k, col in zip(range(N_CLASSES), ["tab:blue", "tab:red"]):
            m = y == k
            a.scatter(z2[m, 0], z2[m, 1], s=8, alpha=.6, c=col, label=IMG_CLASSES[k])
        a.set_title(f"t-SNE del espacio latente - {MODEL_NAMES[kind]} (test)")
        a.legend()
        a.grid(alpha=.3)
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------ experimento completo
def save_checkpoint(model, kind, extra, ckpt_dir=None):
    ckpt_dir = Path(ckpt_dir) if ckpt_dir else project_root() / "models"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    path = ckpt_dir / f"ud8_{kind}.pt"
    torch.save({"state_dict": model.state_dict(), "kind": kind, "latent_dim": LATENT_DIM,
                "classes": IMG_CLASSES, **extra}, path)
    return path


def run_experiments(epochs=25):
    import pandas as pd

    root = project_root()
    exp = root / "experiments"
    exp.mkdir(exist_ok=True)
    device = get_device()
    print(f"Dispositivo: {device}")
    data = load_pneumonia()
    Xva, yva = data["val"]
    Xte, yte = data["test"]

    models, histories, latents, summaries, rows = {}, {}, {}, [], []
    for kind in ["ae", "cvae"]:
        model, hist, best_ep = train_model(kind, data, epochs=epochs, device=device)
        err_val, _ = recon_errors(model, Xva, yva, device)
        err_te, mu_te = recon_errors(model, Xte, yte, device)
        umbral = float(np.percentile(err_val, 95))          # umbral fijado SOLO con validacion
        mse = float(err_te.mean())
        psnr = float(np.mean(10 * np.log10(1.0 / np.maximum(err_te, 1e-10))))
        _, _, kl_te = eval_loss(model, Xte, yte, device, beta=1.0)
        summ = {"modelo": MODEL_NAMES[kind], "mejor_epoca": best_ep, "params": count_params(model),
                "t_epoca_s": round(float(np.mean(hist["epoch_time_s"])), 2),
                "t_total_s": round(float(np.sum(hist["epoch_time_s"])), 2),
                "test_mse": round(mse, 5), "test_psnr_db": round(psnr, 2),
                "test_kl": round(kl_te, 3) if kind == "cvae" else None,
                "umbral_atipico_p95_val": round(umbral, 5),
                "pct_test_sobre_umbral": round(100 * float((err_te > umbral).mean()), 2)}
        path = save_checkpoint(model, kind, {"umbral_p95_val": umbral, "test_mse": mse, "test_psnr_db": psnr})
        register_checkpoint(f"ud8_{kind}", str(path.relative_to(root)), "UD8",
                            "Autoencoder convolucional (deteccion de imagenes atipicas por error de reconstruccion)"
                            if kind == "ae" else "VAE condicional convolucional (generacion por clase y espacio latente)",
                            {"mse": round(mse, 5), "psnr_db": round(psnr, 2)})
        rows.append(["UD8_Latente", MODEL_NAMES[kind], summ["params"], 100.0, summ["t_total_s"], "PSNR_dB_Test", summ["test_psnr_db"]])
        models[kind], histories[kind], latents[kind] = model, hist, mu_te
        summaries.append(summ)
        print("Resumen:", summ)

    pd.DataFrame(summaries).to_csv(exp / "ud8_resultados.csv", index=False)
    pd.DataFrame(rows, columns=["Unidad", "Modelo", "Params_Entrenables", "Pct_Params_Entrenables",
                                "Tiempo_Entreno_s", "Metrica_Test_Nombre", "Metrica_Test_Valor"]
                 ).to_csv(exp / "ud8_ablation_rows.csv", index=False)
    upsert_ablation(rows, ["UD8_Latente"])
    plot_curves(histories, exp / "ud8_curvas.png")
    plot_reconstructions(models, Xte, yte, device, exp / "ud8_reconstrucciones.png")
    plot_generated(models["cvae"], device, exp / "ud8_generadas_cvae.png")
    plot_tsne(latents, yte.numpy(), exp / "ud8_tsne_latente.png")
    (exp / "ud8_historial.json").write_text(json.dumps(histories, indent=2), encoding="utf-8")
    print("\nListo. Archivos en experiments/: ud8_resultados.csv, ud8_curvas.png, ud8_reconstrucciones.png, "
          "ud8_generadas_cvae.png, ud8_tsne_latente.png")
    return pd.DataFrame(summaries)


# ------------------------------------------------------------------ servicio (contrato con el orquestador)
_CACHE = {}


def load_service_model(kind="ae", ckpt_dir=None, device="cpu"):
    ckpt_dir = Path(ckpt_dir) if ckpt_dir else project_root() / "models"
    path = ckpt_dir / f"ud8_{kind}.pt"
    key = (str(path), device)
    if key not in _CACHE:
        if not path.exists():
            raise FileNotFoundError(f"No existe {path}. Entrene UD8 primero: python -m backend.services.ud8_latent_vae")
        ck = torch.load(path, map_location="cpu", weights_only=True)
        model = ConvVAE(latent_dim=ck["latent_dim"], variational=(kind == "cvae"), conditional=(kind == "cvae"))
        model.load_state_dict(ck["state_dict"])
        model.to(device).eval()
        _CACHE[key] = (model, ck)
    return _CACHE[key]


@torch.no_grad()
def run_ud8_vae(image=None, ckpt_dir=None, device="cpu"):
    """Servicio UD8: error de reconstruccion del AE y alerta de imagen atipica (fuera de distribucion)."""
    if image is None:
        return {"unidad": "UD8", "modelo": MODEL_NAMES["ae"], "estado": "sin_entrada"}
    model, ck = load_service_model("ae", ckpt_dir, device)
    x = image_to_tensor(image).to(device)
    recon, mu, _ = model(x)
    err = float(((recon - x) ** 2).mean())
    return {
        "unidad": "UD8",
        "modelo": MODEL_NAMES["ae"],
        "estado": "OK",
        "error_reconstruccion_mse": round(err, 5),
        "umbral_p95_val": round(float(ck["umbral_p95_val"]), 5),
        "es_atipica": bool(err > ck["umbral_p95_val"]),
        "dim_latente": int(ck["latent_dim"]),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="UD8: AE y VAE condicional sobre PneumoniaMNIST")
    ap.add_argument("--epochs", type=int, default=25)
    args = ap.parse_args()
    print(run_experiments(epochs=args.epochs).to_string(index=False))
