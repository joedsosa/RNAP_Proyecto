# UD7 · Análisis de errores reales en test

Dataset SHA-256: `6b4152994809311e178ea57f15661ed0c3ff051b3d395bc976ca41f824719c19`. Total: 624 imágenes de prueba.
Origen CNN: CNN de referencia UD7 reentrenada en el mismo split.
Se usó argmax (sin reajustar el umbral con test). Los tiempos proceden de los entrenamientos registrados.

## Comparación de fallos

| Modelo | FP | FN | Sensibilidad | Especificidad | Macro-F1 |
|---|---:|---:|---:|---:|---:|
| CNN propia | 48 | 1 | 0.9974 | 0.7949 | 0.9122 |
| Fine-Tuning | 29 | 5 | 0.9872 | 0.8761 | 0.9406 |
| LoRA | 63 | 1 | 0.9974 | 0.7308 | 0.8832 |
| Linear Probe | 83 | 17 | 0.9564 | 0.6453 | 0.8165 |

## Casos seleccionados

1. Test #589, LoRA: real neumonia, predicción normal; P(neumonía)=0.4503. Falso negativo: una imagen positiva se clasificó como normal.
2. Test #103, LoRA: real normal, predicción neumonia; P(neumonía)=0.9998. Falso positivo: una imagen normal se clasificó como neumonía.
3. Test #67, LoRA: real normal, predicción neumonia; P(neumonía)=0.9998. Falso positivo: una imagen normal se clasificó como neumonía.

Grad-CAM muestra regiones relacionadas con la predicción, no prueba causalidad ni validez clínica. El equipo debe inspeccionar el PNG y describir los mapas observados sin atribuir hallazgos radiológicos no verificados.
Prototipo académico, no diagnóstico médico.
