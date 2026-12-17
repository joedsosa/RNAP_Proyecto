# Proyecto Final RNAP (UD6-UD10) - Equipo 3
Sistema de Triaje Académico en Imágenes Médicas y Signos Vitales (uso académico, no clínico).
Universidad Tecnológica Centroamericana (UNITEC) · Sistemas Inteligentes · Sección 1905 · Docente: Kevin Eduardo Fúnez.

## Integrantes

| Integrante | Cuenta | Unidad / responsabilidad |
|---|---|---|
| Juan José López Moreira | 12341131 | UD6 · CNN propia con Grad-CAM y Capa 1 (datos, manifest) |
| Douglas Omar Rubi Rivera | 12011121 | UD7 · Transfer Learning (ViT) y LoRA |
| Felix Andy Velasquez Valle | 12011320 | UD8 · Autoencoder, VAE condicional y aumentación |
| Luis Andrés Varela Romero | 1251078 | UD9 · RNN, LSTM y GRU sobre ECG |
| Joed Francisco Sosa Castellano | 12211012 | UD10 · Orquestador, fusión tardía, app Gradio e integración |

## Arquitectura de 3 capas

| Capa | Carpetas | Contenido |
|---|---|---|
| 1. Datos y persistencia | /data, /models | `get_data.py`, `manifest.csv`, checkpoints y `manifest_models.json` |
| 2. Lógica Deep Learning | /backend, /experiments | Servicios UD6-UD9, orquestador `RNAPBackendService`, resultados y figuras |
| 3. Presentación | /frontend, /docs | App Gradio, Manual de Usuario y auditoría ética |

Datos: MedMNIST v2 (PneumoniaMNIST 64x64, CC BY 4.0) + MIT-BIH Arrhythmia (PhysioNet, ODC-By 1.0).
Los `.npz` de `data/` no se suben al repo: se regeneran con `python data/get_data.py` (SEED = 42, menos de 300 MB).

## Cómo ejecutar (desde la raíz del proyecto, con GPU en Colab)

```bash
pip install -r requirements.txt
python data/get_data.py
```

| Unidad | Comando | Salidas en experiments/ |
|---|---|---|
| UD6 CNN propia + Grad-CAM | `python -m backend.services.ud6_cnn --epochs 20` | ud6_resultados.csv, ud6_curvas.png, ud6_confusion.png, ud6_gradcam.png |
| UD7 Transfer + LoRA | `python -m backend.services.ud7_transfer_lora --epochs 8` | ud7_resultados.csv, ud7_curvas.png, ud7_confusion.png |
| UD7 comparación y fallos | `python experiments/ud7_compare.py` | ud7_comparacion_final.csv, ud7_fallos_gradcam.png |
| UD8 AE / VAE condicional | `python -m backend.services.ud8_latent_vae --epochs 25` | ud8_resultados.csv, ud8_reconstrucciones.png, ud8_generadas_cvae.png, ud8_tsne_latente.png |
| UD8 aumentación con CVAE | `python experiments/ud8_augmentation.py` | ud8_augmentation/resultados.csv, comparacion.png |
| UD9 RNN / LSTM / GRU | `python -m backend.services.ud9_sequences --epochs 20` | ud9_resultados.csv, ud9_curvas.png, ud9_confusion.png |
| UD10 fusión tardía | `python experiments/ud10_demo_pipeline.py` | ud10_escenarios_fusion.csv, ud10_resumen_fusion.csv |
| UD10 casos de fallo | `python experiments/ud10_casos_fallo.py` | ud10_casos_fallo.png, ud10_casos_fallo.csv |
| UD10 consolidar tabla | `python experiments/ud10_consolidar.py` | ablation_summary.csv ordenada y manifest completo |
| UD10 App Gradio | `python frontend/app_gradio.py` | enlace público en Colab |

Cada script de entrenamiento actualiza `experiments/ablation_summary.csv` y `models/manifest_models.json`.

## Contrato de servicios (Capa 2 -> Capa 3)
- `run_ud6_cnn(image, gradcam_map=False)` -> `{'prob_neumonia', 'clase_pred', ...}`
- `run_ud7_transfer(image, mode='lora', gradcam=False)` -> `{'prob_neumonia', 'clase_pred', 'gradcam', ...}`
- `run_ud8_vae(image)` -> `{'error_reconstruccion_mse', 'umbral_p95_val', 'es_atipica', ...}`
- `run_ud9_seq(beat, arch='GRU')` -> `{'riesgo_secuencial', 'clase_pred', 'probabilidades', ...}`
- `RNAPBackendService().predict_multimodal(image, beat)` -> DTO con `vision`, `secuencia` y `fusion_tardia`

La app (Capa 3) solo llama a `RNAPBackendService`: no carga modelos ni hace inferencia por su cuenta.

## Fusión tardía
`score = 0.6 * riesgo_visual + 0.4 * riesgo_secuencial`, con riesgo visual = promedio de P(neumonía) de UD6 y UD7, y
riesgo secuencial = 1 - P(N) de la GRU. Nivel: bajo < 0.40 <= medio < 0.70 <= alto.
Si UD8 marca la imagen como atípica, el nivel mínimo es "medio". Si falta una fuente, se usa solo la otra.

## Documentación
- `docs/Manual_Usuario_Final_Equipo3.docx`: manual de usuario e informe final.
- `docs/auditoria_etica.md`: auditoría ética biomédica.
- `experiments/ud10_casos_fallo.png`: tres casos reales de fallo.

Prototipo académico: no realiza diagnóstico médico.
