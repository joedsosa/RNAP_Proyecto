
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from backend.services.common import (
    SEED, get_device, load_pneumonia, set_seed
)
from backend.services.ud6_cnn import train
from backend.services.ud8_latent_vae import train_model


def clean_splits(data):
    """Evita imágenes idénticas entre los conjuntos."""
    clean = {}
    seen = set()

    for split in ("test", "val", "train"):
        images, labels = data[split]
        keep = []
        hashes = []

        for i, image in enumerate(images):
            digest = hashlib.sha256(
                image.numpy().tobytes()
            ).hexdigest()

            if digest not in seen:
                keep.append(i)
                hashes.append(digest)

        seen.update(hashes)
        clean[split] = (images[keep], labels[keep])

        print(f"{split}: {len(keep)} imágenes conservadas")

    return clean


def run_experiment(epochs, vae_epochs, output_dir):
    set_seed(SEED)
    device = get_device()

    print(f"Dispositivo: {device}")

    data = clean_splits(load_pneumonia())

    X_train, y_train = data["train"]

    counts = torch.bincount(y_train, minlength=2)

    minority = int(counts.argmin())
    num_synthetic = int(counts.max() - counts.min())

    if num_synthetic == 0:
        raise ValueError("El conjunto ya está balanceado.")

    print("Distribución original:", counts.tolist())

    # Experimento A: CNN sin imágenes sintéticas.
    _, _, metrics_a, summary_a = train(
        data,
        epochs=epochs,
        device=device
    )

    # Entrenar el CVAE exclusivamente con los datos
    # de entrenamiento y seleccionar usando validación.
    cvae, _, _ = train_model(
        "cvae",
        data,
        epochs=vae_epochs,
        device=device
    )

    cvae.eval()
    set_seed(SEED)

    synthetic_batches = []

    # Generación de imágenes sintéticas por lotes.
    for start in range(0, num_synthetic, 128):
        n = min(128, num_synthetic - start)

        images = cvae.generate(
            n,
            clase=minority,
            device=device
        )

        synthetic_batches.append(images.cpu())

    synthetic_images = torch.cat(synthetic_batches)

    synthetic_labels = torch.full(
        (num_synthetic,),
        minority,
        dtype=torch.long
    )

    X_augmented = torch.cat([
        X_train,
        synthetic_images
    ])

    y_augmented = torch.cat([
        y_train,
        synthetic_labels
    ])

    # Validación y test permanecen sin cambios.
    augmented_data = {
        "train": (X_augmented, y_augmented),
        "val": data["val"],
        "test": data["test"]
    }

    print(
        "Distribución aumentada:",
        torch.bincount(y_augmented).tolist()
    )

    # Experimento B: CNN con imágenes sintéticas.
    _, _, metrics_b, summary_b = train(
        augmented_data,
        epochs=epochs,
        device=device
    )

    # Guardar resultados reales.
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    results = pd.DataFrame([
        {
            "experimento": "Sin CVAE",
            "imagenes_sinteticas": 0,
            **summary_a
        },
        {
            "experimento": "Con CVAE",
            "imagenes_sinteticas": num_synthetic,
            **summary_b
        }
    ])

    results.to_csv(
        output / "resultados.csv",
        index=False
    )

    details = {
        "seed": SEED,
        "epochs_cnn": epochs,
        "epochs_cvae": vae_epochs,
        "clase_minoritaria": minority,
        "imagenes_sinteticas": num_synthetic,
        "distribucion_original": counts.tolist(),
        "distribucion_aumentada": (
            torch.bincount(y_augmented).tolist()
        ),
        "sin_cvae": metrics_a,
        "con_cvae": metrics_b
    }

    (output / "metricas.json").write_text(
        json.dumps(details, indent=2),
        encoding="utf-8"
    )

    print("\nRESULTADOS FINALES")
    print(results.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="UD8: Aumentación de datos con CVAE"
    )

    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--vae-epochs", type=int, default=25)
    parser.add_argument(
        "--output-dir",
        default="experiments/ud8_augmentation"
    )

    args = parser.parse_args()

    run_experiment(
        args.epochs,
        args.vae_epochs,
        args.output_dir
    )
