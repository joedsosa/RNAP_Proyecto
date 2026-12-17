"""frontend/app_gradio.py - Capa 3 (Presentacion y Observabilidad), UD10. Equipo 3.

Reglas de capas:
- Esta interfaz SOLO llama a RNAPBackendService (Capa 2). No carga checkpoints, no entrena y no hace inferencia
  por su cuenta: todo lo que muestra viene del DTO/JSON que devuelve el backend.
- Lo unico que lee directamente son resultados ya guardados en experiments/ (CSV y PNG) para el tablero de ablacion.

Uso (desde la raiz del proyecto):  python frontend/app_gradio.py          (en Colab abre un enlace publico)
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import gradio as gr  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from backend.services.pipeline import AVISO_ACADEMICO, RNAPBackendService  # noqa: E402

svc = RNAPBackendService()
EXP = ROOT / "experiments"
COLOR_NIVEL = {"bajo": "#15803d", "medio": "#b45309", "alto": "#b91c1c", None: "#475569"}


# ------------------------------------------------------------------ helpers de visualizacion (sin modelos)
def _to_gray64(image):
    """Imagen subida por el usuario -> arreglo 2D (el backend hace el preprocesamiento real)."""
    if image is None:
        return None
    a = np.asarray(image, dtype=np.float32)
    if a.ndim == 3:
        a = a[..., :3].mean(-1)
    return a / 255.0 if a.max() > 1 else a


def _fig_imagen(image, cam):
    fig, ax = plt.subplots(1, 2, figsize=(7, 3.4))
    ax[0].imshow(image, cmap="gray")
    ax[0].set_title("Imagen de entrada")
    ax[1].imshow(np.asarray(Image_resize(image, 64)), cmap="gray")
    if cam is not None:
        ax[1].imshow(np.asarray(cam), cmap="jet", alpha=0.45)
        ax[1].set_title("Grad-CAM (ViT + LoRA)")
    else:
        ax[1].set_title("Grad-CAM no disponible")
    for a in ax:
        a.axis("off")
    plt.tight_layout()
    return fig


def Image_resize(img, size):
    from PIL import Image
    a = np.asarray(img, dtype=np.float32)
    return np.asarray(Image.fromarray((a * 255).clip(0, 255).astype(np.uint8)).resize((size, size))) / 255.0


def _fig_ecg(beat, dto_seq):
    fig, ax = plt.subplots(figsize=(7, 2.6))
    ax.plot(np.asarray(beat).reshape(-1), color="#0f766e")
    titulo = "Latido ECG"
    if dto_seq and dto_seq.get("estado") == "OK":
        titulo += f" - clase predicha: {dto_seq['clase_pred']} (riesgo {dto_seq['riesgo_secuencial']:.2f})"
    ax.set_title(titulo)
    ax.set_xlabel("Muestra")
    ax.set_ylabel("mV")
    ax.grid(alpha=.3)
    plt.tight_layout()
    return fig


def _resumen_md(dto, info):
    f = dto["fusion_tardia"]
    if f.get("estado") != "OK":
        return "### Cargue una imagen, un latido o ambos."
    col = COLOR_NIVEL.get(f["nivel"])
    md = [f"## Nivel de triaje: <span style='color:{col}'>{f['nivel'].upper()}</span> "
          f"(score {f['score_triaje']:.3f})"]
    v = dto.get("vision")
    if v:
        r7 = v["ud7_transfer_lora"]
        if r7.get("estado") == "OK":
            md.append(f"- **Imagen (UD7):** {r7['clase_pred']} - P(neumonia) = {r7['prob_neumonia']:.3f}")
        r8 = v["ud8_latente"]
        if r8.get("estado") == "OK":
            md.append(f"- **Control UD8:** error de reconstruccion {r8['error_reconstruccion_mse']:.4f} "
                      f"(umbral {r8['umbral_p95_val']:.4f}) -> {'ATIPICA' if r8['es_atipica'] else 'dentro de lo esperado'}")
        r6 = v["ud6_cnn"]
        md.append(f"- **CNN propia (UD6):** {r6.get('clase_pred', r6.get('estado'))}")
    s = dto.get("secuencia")
    if s and s.get("estado") == "OK":
        md.append(f"- **ECG (UD9 {s['arquitectura']}):** latido {s['clase_pred']} - riesgo {s['riesgo_secuencial']:.3f}")
    if info:
        reales = ", ".join(f"{k}: {v['clase_real']}" for k, v in info.items())
        md.append(f"- *Etiqueta real del ejemplo de test:* {reales}")
    md += [f"> {a}" for a in f["avisos"]]
    md.append(f"\nLatencia del backend: {dto['latencia_ms']} ms en {dto['dispositivo']}")
    return "\n".join(md)


# ------------------------------------------------------------------ acciones
def analizar(image, beat, info=None):
    dto = svc.predict_multimodal(image=image, beat=beat, gradcam=True)
    cam = None
    if dto.get("vision"):
        cam = dto["vision"]["ud7_transfer_lora"].pop("gradcam", None)
    fig_img = _fig_imagen(image, cam) if image is not None else None
    fig_ecg = _fig_ecg(beat, dto.get("secuencia")) if beat is not None else None
    return _resumen_md(dto, info), fig_img, fig_ecg, json.dumps(dto, indent=2, ensure_ascii=False)


def analizar_subida(imagen_subida, csv_ecg):
    image = _to_gray64(imagen_subida)
    beat = None
    if csv_ecg is not None:
        path = csv_ecg if isinstance(csv_ecg, str) else csv_ecg.name
        beat = np.loadtxt(path, delimiter=",", dtype=np.float32).reshape(-1)
        if beat.size != 187:
            return f"### El CSV debe tener 187 valores (tiene {beat.size}).", None, None, "{}"
    return analizar(image, beat)


def analizar_ejemplo(img_sel, ecg_sel):
    img_c = {"Normal": 0, "Neumonia": 1, "Sin imagen": None}[img_sel]
    ecg_c = None if ecg_sel == "Sin ECG" else ecg_sel[0]
    image, beat, info = svc.sample_case(img_clase=img_c, ecg_clase=ecg_c)
    return analizar(image, beat, info)


def tabla_ablacion():
    p = EXP / "ablation_summary.csv"
    return pd.read_csv(p) if p.exists() else pd.DataFrame({"aviso": ["Aun no existe experiments/ablation_summary.csv"]})


def figuras():
    nombres = ["ud6_curvas", "ud6_confusion", "ud6_gradcam", "ud7_curvas", "ud7_confusion", "ud8_curvas",
               "ud8_reconstrucciones", "ud8_generadas_cvae", "ud8_tsne_latente", "ud8_augmentation/comparacion",
               "ud9_curvas", "ud9_confusion"]
    return [(str(EXP / f"{n}.png"), n) for n in nombres if (EXP / f"{n}.png").exists()]


def casos_fallo():
    """Lee los casos de fallo ya calculados por experiments/ud10_casos_fallo.py (no carga modelos)."""
    p = EXP / "ud10_casos_fallo.csv"
    tabla = (pd.read_csv(p)[["caso", "tipo", "indice_test", "real", "score", "nivel", "nivel_esperado", "detalle"]]
             if p.exists() else pd.DataFrame({"aviso": ["Corra: python experiments/ud10_casos_fallo.py"]}))
    imgs = [(str(EXP / f), t) for f, t in [("ud10_casos_fallo.png", "Sistema completo: 3 casos de fallo"),
                                          ("ud7_fallos_gradcam.png", "UD7: fallos del ViT con Grad-CAM")]
            if (EXP / f).exists()]
    return tabla, imgs


TEXTO_FALLOS = """
**Caso 1 - Falso positivo visual (test #103).** Una radiografia normal recibe P(neumonia) cercana a 1.0 en la CNN (UD6)
y en el ViT (UD7). El Grad-CAM se concentra en el borde superior (zona de clavículas y cuello) y en un punto de la base,
no en un patron pulmonar difuso: el modelo usa pistas que no tienen que ver con la enfermedad. Resultado: MEDIO en vez de BAJO.

**Caso 2 - Arritmia no detectada (latido S).** La GRU (UD9) clasifica el latido supraventricular como normal con
P(N) = 0.995. Pasa con casi todos los latidos S de test: hay muy pocos en entrenamiento y su forma es parecida a la de
un latido normal (la diferencia esta en el ritmo, que una ventana de un solo latido no ve). Resultado: BAJO.

**Caso 3 - La regla de fusion diluye una neumonia segura.** Con riesgo visual 1.0 y ECG normal, el score maximo es
0.6 x 1.0 = 0.60: la regla nunca llega a ALTO si el ECG es normal. Es un fallo de diseño, no de un modelo.
"""


# ------------------------------------------------------------------ interfaz
with gr.Blocks(title="RNAP Equipo 3 - Triaje academico") as demo:
    gr.Markdown("# Sistema de Triaje Academico en Imagenes Medicas y Signos Vitales\n"
                f"**{AVISO_ACADEMICO}** Proyecto Final RNAP (UD6-UD10), Equipo 3.")
    with gr.Tab("Triaje multimodal"):
        with gr.Row():
            with gr.Column():
                gr.Markdown("### Opcion A: ejemplo del conjunto de test")
                img_sel = gr.Radio(["Normal", "Neumonia", "Sin imagen"], value="Neumonia", label="Radiografia")
                ecg_sel = gr.Radio(["N (normal)", "S (supraventricular)", "V (ventricular)", "F (fusion)", "Sin ECG"],
                                   value="N (normal)", label="Latido ECG (MIT-BIH)")
                btn_ej = gr.Button("Cargar ejemplo y analizar", variant="primary")
                gr.Markdown("### Opcion B: subir datos propios")
                img_in = gr.Image(label="Radiografia de torax (se convierte a 64x64 en gris)", type="numpy")
                csv_in = gr.File(label="Latido ECG en CSV (187 valores en mV, separados por coma)", file_types=[".csv"])
                btn_up = gr.Button("Analizar datos subidos")
            with gr.Column():
                out_md = gr.Markdown()
                out_img = gr.Plot(label="Imagen y Grad-CAM")
                out_ecg = gr.Plot(label="ECG")
                with gr.Accordion("DTO JSON devuelto por la Capa 2", open=False):
                    out_json = gr.Code(language="json")
        salidas = [out_md, out_img, out_ecg, out_json]
        btn_ej.click(analizar_ejemplo, [img_sel, ecg_sel], salidas)
        btn_up.click(analizar_subida, [img_in, csv_in], salidas)

    with gr.Tab("Tablero de ablacion"):
        gr.Markdown("Resultados en test de cada unidad (experiments/ablation_summary.csv).")
        tabla = gr.Dataframe(value=tabla_ablacion, interactive=False)
        galeria = gr.Gallery(value=figuras, columns=2, height="auto", label="Curvas y visualizaciones")
        gr.Button("Actualizar").click(lambda: (tabla_ablacion(), figuras()), None, [tabla, galeria])

    with gr.Tab("Casos de fallo"):
        gr.Markdown("Tres fallos reales del sistema completo sobre datos de prueba "
                    "(generados con experiments/ud10_casos_fallo.py).")
        tabla_f = gr.Dataframe(interactive=False)
        gal_f = gr.Gallery(columns=1, height="auto", label="Figuras de los fallos")
        gr.Markdown(TEXTO_FALLOS)
        demo.load(casos_fallo, None, [tabla_f, gal_f])

    with gr.Tab("Uso responsable"):
        gr.Markdown(
            "### Auditoria etica (resumen)\n"
            "- Prototipo **academico**: no sustituye a un profesional de salud ni se usa con pacientes reales.\n"
            "- **Falsos negativos:** el modelo prioriza el recall de neumonia; un resultado 'bajo' no descarta enfermedad.\n"
            "- **Datos:** PneumoniaMNIST (pediatrico, un solo hospital) y MIT-BIH (48 registros): pueden no "
            "representar a otras poblaciones.\n"
            "- **Clases raras del ECG (S y F):** casi no se detectan por la poca cantidad de ejemplos.\n"
            "- **Imagenes atipicas:** el autoencoder (UD8) avisa cuando la imagen no se parece a las de entrenamiento.\n"
            "- **Regla de fusion:** con ECG normal el score maximo es 0.6, asi que una neumonia segura queda en 'medio'.\n\n"
            "La auditoria completa esta en docs/auditoria_etica.md y en el Manual de Usuario.\n")

if __name__ == "__main__":
    import os
    en_colab = "COLAB_RELEASE_TAG" in os.environ or os.path.isdir("/content")
    demo.launch(share=en_colab or "--share" in sys.argv)
