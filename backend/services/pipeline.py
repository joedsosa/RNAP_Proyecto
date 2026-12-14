"""backend/services/pipeline.py - Orquestador de Capa 2 (UD10): RNAPBackendService.

Une los servicios de cada unidad y aplica la FUSION TARDIA declarada del Equipo 3:

    rama visual     : UD7 (ViT + LoRA) -> prob_neumonia      (si existe UD6, se promedia con la CNN propia)
    control visual  : UD8 (Autoencoder) -> es_atipica         (imagen fuera de distribucion)
    rama secuencial : UD9 (GRU)        -> riesgo_secuencial   (1 - P(latido normal))

    score_triaje = w_img * riesgo_visual + w_seq * riesgo_secuencial      (w_img = 0.6, w_seq = 0.4)
    nivel: bajo (< 0.40) | medio (0.40 - 0.70) | alto (>= 0.70)
    Si UD8 marca la imagen como atipica, el nivel nunca baja de 'medio' y se agrega un aviso.
    Si solo llega una modalidad, se usa solo esa (los pesos se renormalizan).

Reglas de capas: este modulo no importa gradio/streamlit, no tiene rutas absolutas y devuelve
diccionarios JSON-serializables (DTOs). La Capa 3 solo llama a predict_multimodal().
Prototipo de uso estrictamente academico: no realiza diagnostico medico.
"""
import time

from backend.services.common import get_device

AVISO_ACADEMICO = "Prototipo de uso estrictamente academico. No realiza diagnostico medico."
UMBRAL_MEDIO, UMBRAL_ALTO = 0.40, 0.70


def _safe(fn, unidad, *args, **kwargs):
    """Ejecuta un servicio; si falla o aun no existe, devuelve un DTO de error en vez de romper el pipeline."""
    try:
        return fn(*args, **kwargs)
    except Exception as e:  # noqa: BLE001 - el orquestador no debe caerse por una unidad
        return {"unidad": unidad, "estado": "no_disponible", "detalle": f"{type(e).__name__}: {e}"}


def _run_ud6(image, device):
    # UD6 (CNN propia) es del Integrante 1. Si su servicio todavia no existe, el pipeline sigue sin el.
    from backend.services.ud6_cnn import run_ud6_cnn
    return run_ud6_cnn(image)


class RNAPBackendService:
    def __init__(self, w_img=0.6, w_seq=0.4, vision_mode="lora", seq_arch="GRU", ckpt_dir=None, device=None):
        self.w_img, self.w_seq = w_img, w_seq
        self.vision_mode, self.seq_arch = vision_mode, seq_arch
        self.ckpt_dir = ckpt_dir
        self.device = device or get_device()

    # ---------------------------------------------------------------- ramas
    def predict_image(self, image, gradcam=False):
        from backend.services.ud7_transfer_lora import run_ud7_transfer
        from backend.services.ud8_latent_vae import run_ud8_vae

        r6 = _safe(_run_ud6, "UD6", image, self.device)
        r7 = _safe(run_ud7_transfer, "UD7", image, mode=self.vision_mode, ckpt_dir=self.ckpt_dir, device=self.device,
                   gradcam=gradcam)
        r8 = _safe(run_ud8_vae, "UD8", image, ckpt_dir=self.ckpt_dir, device=self.device)

        probs = [r["prob_neumonia"] for r in (r6, r7) if r.get("estado") == "OK" and "prob_neumonia" in r]
        riesgo = round(sum(probs) / len(probs), 4) if probs else None
        return {"ud6_cnn": r6, "ud7_transfer_lora": r7, "ud8_latente": r8,
                "riesgo_visual": riesgo, "modelos_visuales_usados": len(probs)}

    def predict_series(self, beat):
        from backend.services.ud9_sequences import run_ud9_seq

        return _safe(run_ud9_seq, "UD9", beat, arch=self.seq_arch, ckpt_dir=self.ckpt_dir, device=self.device)

    # ---------------------------------------------------------------- fusion tardia
    def fuse(self, image_out=None, series_out=None):
        rv = image_out.get("riesgo_visual") if image_out else None
        rs = series_out.get("riesgo_secuencial") if series_out and series_out.get("estado") == "OK" else None
        partes = [(self.w_img, rv), (self.w_seq, rs)]
        partes = [(w, r) for w, r in partes if r is not None]
        if not partes:
            return {"estado": "sin_datos", "score_triaje": None, "nivel": None, "avisos": [AVISO_ACADEMICO]}
        score = sum(w * r for w, r in partes) / sum(w for w, _ in partes)
        nivel = "alto" if score >= UMBRAL_ALTO else "medio" if score >= UMBRAL_MEDIO else "bajo"
        avisos = []
        atipica = bool(image_out and image_out.get("ud8_latente", {}).get("es_atipica"))
        if atipica:
            avisos.append("La imagen es atipica para el modelo (UD8): el resultado visual es poco confiable.")
            if nivel == "bajo":
                nivel = "medio"
        if rv is None:
            avisos.append("Sin rama visual: el score usa solo el ECG.")
        if rs is None:
            avisos.append("Sin rama secuencial: el score usa solo la imagen.")
        avisos.append(AVISO_ACADEMICO)
        return {
            "estado": "OK",
            "score_triaje": round(score, 4),
            "nivel": nivel,
            "pesos": {"visual": self.w_img if rv is not None else 0.0, "secuencial": self.w_seq if rs is not None else 0.0},
            "riesgo_visual": rv,
            "riesgo_secuencial": rs,
            "imagen_atipica": atipica,
            "avisos": avisos,
        }

    # ---------------------------------------------------------------- casos de ejemplo (acceso a datos de TEST)
    def sample_case(self, img_clase=None, ecg_clase=None, seed=None):
        """Devuelve (imagen 64x64 en [0,1], latido ECG crudo en mV, info) tomados SOLO de los splits de test.

        img_clase: 0 normal | 1 neumonia | None. ecg_clase: 'N' | 'S' | 'V' | 'F' | None.
        La Capa 3 usa esto para cargar ejemplos sin leer archivos ni checkpoints por su cuenta.
        """
        import numpy as np

        from backend.services.common import IMG_CLASSES, load_pneumonia, project_root

        rng = np.random.RandomState(seed)
        if not hasattr(self, "_test_cache"):
            Xte, yte = load_pneumonia()["test"]
            ecg = None
            npz = project_root() / "data" / "ecg" / "mitbih_beats_187.npz"
            if npz.exists():
                d = np.load(npz)
                ecg = (d["x_test"], d["y_test"])
            self._test_cache = (Xte, yte.numpy(), ecg)
        Xte, yte, ecg = self._test_cache
        info = {}
        image = beat = None
        if img_clase is not None:
            i = int(rng.choice(np.where(yte == int(img_clase))[0]))
            image = Xte[i, 0].numpy()
            info["imagen"] = {"indice_test": i, "clase_real": IMG_CLASSES[int(yte[i])]}
        if ecg_clase is not None and ecg is not None:
            from backend.services.ud9_sequences import CLASSES as ECG_CLASSES
            k = ECG_CLASSES.index(ecg_clase)
            idx = np.where(ecg[1] == k)[0]
            if len(idx):
                j = int(rng.choice(idx))
                beat = np.asarray(ecg[0][j], dtype=np.float32).reshape(-1)
                info["ecg"] = {"indice_test": j, "clase_real": ecg_clase}
        return image, beat, info

    # ---------------------------------------------------------------- punto de entrada para la Capa 3
    def predict_multimodal(self, image=None, beat=None, gradcam=False):
        t0 = time.time()
        img = self.predict_image(image, gradcam=gradcam) if image is not None else None
        seq = self.predict_series(beat) if beat is not None else None
        return {
            "estado": "OK",
            "vision": img,
            "secuencia": seq,
            "fusion_tardia": self.fuse(img, seq),
            "latencia_ms": round(1000 * (time.time() - t0), 1),
            "dispositivo": self.device,
        }
