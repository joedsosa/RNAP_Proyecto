# Proyecto Final RNAP (UD6-UD10) - Equipo 3
Sistema de Triaje Academico en Imagenes Medicas y Signos Vitales (uso academico, no clinico)

Capa 1 Datos: /data, /models | Capa 2 Logica DL: /backend, /experiments | Capa 3 Presentacion: /frontend, /docs
Datos: MedMNIST v2 (PneumoniaMNIST 64x64, CC BY 4.0) + MIT-BIH Arrhythmia (PhysioNet, ODC-By 1.0)
Reproducir datos: python data/get_data.py (SEED=42, max 300 MB). Descarga PneumoniaMNIST y construye los latidos MIT-BIH
(particion por paciente 70/15/15), audita el leakage y escribe data/manifest.csv.
Integrantes: completar nombres.

## Como ejecutar (desde la raiz del proyecto, con GPU)
pip install -r requirements.txt

| Unidad | Comando | Salidas en experiments/ |
|---|---|---|
| UD6 CNN propia + Grad-CAM | python -m backend.services.ud6_cnn --epochs 20 | ud6_resultados.csv, ud6_curvas.png, ud6_confusion.png, ud6_gradcam.png |
| UD7 Transfer + LoRA | python -m backend.services.ud7_transfer_lora --epochs 8 | ud7_resultados.csv, ud7_curvas.png, ud7_confusion.png |
| UD8 AE / VAE condicional | python -m backend.services.ud8_latent_vae --epochs 25 | ud8_resultados.csv, ud8_curvas.png, ud8_reconstrucciones.png, ud8_generadas_cvae.png, ud8_tsne_latente.png |
| UD9 RNN / LSTM / GRU | experiments (Integrante 4) | ud9_resultados.csv, ud9_curvas.png, ud9_confusion.png |
| UD10 App Gradio | python frontend/app_gradio.py | enlace publico en Colab |
| UD10 Orquestador | python experiments/ud10_demo_pipeline.py | ud10_escenarios_fusion.csv, ud10_resumen_fusion.csv, ud10_ejemplo_dto.json |

En Colab: abrir experiments/hito2_integrantes_2_3_5.ipynb y correr las celdas en orden.
Cada script actualiza experiments/ablation_summary.csv y models/manifest_models.json.

## Contrato de servicios (Capa 2 -> Capa 3)
- run_ud7_transfer(image, mode='lora') -> {'prob_neumonia', 'clase_pred', ...}
- run_ud8_vae(image) -> {'error_reconstruccion_mse', 'es_atipica', ...}
- run_ud9_seq(beat, arch='GRU') -> {'riesgo_secuencial', 'clase_pred', ...}
- RNAPBackendService().predict_multimodal(image, beat) -> DTO con 'fusion_tardia': {'score_triaje', 'nivel', 'avisos'}
- run_ud6_cnn(image, gradcam_map=False) -> {'prob_neumonia', 'clase_pred', ...}
- La rama visual de la fusion promedia UD6 (CNN propia) y UD7 (ViT + LoRA).

Fusion tardia: score = 0.6 * riesgo_visual + 0.4 * riesgo_secuencial; nivel bajo < 0.40 <= medio < 0.70 <= alto.
Si UD8 marca la imagen como atipica, el nivel minimo es 'medio'.
