# UD8 — Estudio de aumentación de datos mediante CVAE

**Responsable:** Felix Andy Velasquez Valle.

## Objetivo

Evaluar el impacto de las imágenes sintéticas generadas mediante un VAE condicional sobre el rendimiento de una red neuronal convolucional.

## Metodología

Se entrenaron dos clasificadores CNN durante 20 épocas cada uno, utilizando una semilla de 42. El CVAE se entrenó durante 25 épocas y generó 2,280 imágenes sintéticas de la clase minoritaria.

El experimento utiliza las particiones definitivas del proyecto, conservando el conjunto de entrenamiento y eliminando imágenes repetidas entre los conjuntos. La aumentación se aplicó exclusivamente durante el entrenamiento.

## Resultados

| Métrica | Sin CVAE | Con CVAE |
|---|---:|---:|
| Exactitud | 93.59% | 90.22% |
| Macro-F1 | 92.90% | 88.88% |
| Recall normal | 83.33% | 73.93% |
| Recall neumonía | 99.74% | 100.00% |.

## Conclusión

La incorporación de imágenes sintéticas redujo el Macro-F1 en 4.02 puntos porcentuales. Aunque el modelo alcanzó una sensibilidad del 100% para neumonía en el conjunto de prueba, disminuyó su capacidad para reconocer imágenes de la clase normal.

Por consiguiente, la aumentación mediante CVAE no produjo una mejora general bajo las condiciones evaluadas. Se recomienda investigar la calidad y diversidad de las muestras sintéticas antes de utilizarlas en el clasificador definitivo.

El experimento corresponde a una ejecución y no permite establecer conclusiones clínicas ni atribuir las diferencias exclusivamente al CVAE.

El sistema es estrictamente académico y no constituye una herramienta de diagnóstico médico.