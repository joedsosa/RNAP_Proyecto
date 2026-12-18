# Auditoría ética biomédica · Equipo 3

Sistema de Triaje Académico en Imágenes Médicas y Signos Vitales. **Prototipo exclusivamente académico: no realiza
diagnóstico médico ni debe usarse con pacientes.**

## 1. Propósito y límites de uso

El sistema estima un nivel de prioridad (bajo, medio, alto) a partir de una radiografía de tórax y un latido de ECG.
Se construyó para practicar las unidades UD6 a UD10 del curso. No fue validado clínicamente, no tiene aprobación
de ninguna autoridad sanitaria y sus datos de prueba no representan a una población real de pacientes. Todas las
salidas de la aplicación muestran el aviso de uso académico.

## 2. Datos, licencias y privacidad

| Dataset | Origen | Licencia | Privacidad |
|---|---|---|---|
| PneumoniaMNIST (MedMNIST v2) | Radiografías pediátricas (1 a 5 años) del Guangzhou Women and Children's Medical Center (Kermany et al., 2018) | CC BY 4.0 | Imágenes anonimizadas y reducidas a 64×64 |
| MIT-BIH Arrhythmia | 48 registros de 47 pacientes del Beth Israel Hospital de Boston, 1975-1979 (Moody y Mark, 2001) | ODC-By 1.0 | Registros anonimizados, sin datos personales |

Ambos datasets son públicos y su uso académico está permitido citando la fuente. El sistema no guarda las
imágenes ni los archivos que el usuario sube en la aplicación.

## 3. Sesgos identificados

1. **Población limitada.** Las radiografías son solo de niños de un hospital en China y los ECG son de adultos de un
   hospital de Boston grabados hace casi 50 años. Los resultados no se pueden generalizar a adultos, a otros equipos de
   rayos X ni a otras poblaciones.
2. **Desbalance de clases.** En entrenamiento hay casi tres radiografías con neumonía por cada normal, y el 86 % de los
   latidos son normales (la clase F tiene solo 631 ejemplos). Por eso los modelos visuales detectan casi todas las
   neumonías (recall 0.97 a 1.00) pero confunden entre el 12 % y el 35 % de los casos normales.
3. **Clases minoritarias y pacientes nuevos en el ECG.** La GRU de 5 clases pierde el 34 % de los latidos S y clasifica
   como normales 64 de los 462 de prueba (caso de fallo 2). Además, su Macro-F1 de 0.843 se mide con partición
   cronológica (el mismo paciente está en train y test); con pacientes nuevos baja a 0.444 y casi no detecta S ni F.
   Un sistema así subestimaría arritmias supraventriculares en personas que nunca vio.
4. **Pistas espurias.** En el caso de fallo 1, el Grad-CAM se concentra en el borde superior de la imagen (zona de
   clavículas y cuello) y no en el pulmón. El modelo puede aprender marcas del equipo o de la posición del paciente.
5. **Datos sintéticos.** La aumentación con el CVAE (UD8) bajó el Macro-F1 de 0.929 a 0.889 y empeoró el recall de la
   clase normal. Las imágenes generadas no deben usarse sin revisar su calidad.

## 4. Riesgos y mitigaciones

| Riesgo | Consecuencia | Mitigación en el prototipo |
|---|---|---|
| Uso como diagnóstico real | Decisiones médicas sin respaldo | Aviso académico en todas las salidas y en la interfaz |
| Falso negativo (enfermo clasificado "bajo") | Retraso en la atención | Se priorizó el recall de neumonía; la app aclara que "bajo" no descarta enfermedad |
| Falso positivo | Alarma innecesaria | Se muestran las probabilidades de cada modelo y el Grad-CAM para revisar |
| Imagen distinta a las de entrenamiento | Predicción poco confiable | El autoencoder (UD8) marca la imagen como atípica y el nivel no baja de "medio" |
| Regla de fusión fija (0.6/0.4) | Una neumonía segura con ECG normal queda en "medio" (caso de fallo 3) | Documentado como limitación; propuesta: regla de máximo si una rama supera 0.9 |
| Fuga de datos en la evaluación | Métricas infladas | Splits oficiales, ECG cronológico con auditoría y control por paciente reportado, duplicados quitados de val, test evaluado una sola vez |

## 5. Transparencia y reproducibilidad

- Semilla fija (SEED = 42) y descarga reproducible con `data/get_data.py`.
- `data/manifest.csv` registra la fuente, la licencia y el tamaño de cada partición.
- `models/manifest_models.json` registra cada checkpoint con sus métricas de prueba.
- `experiments/ablation_summary.csv` reúne todos los resultados para comparar los modelos.
- Grad-CAM muestra qué regiones influyen en la predicción, pero no prueba causalidad ni validez clínica.

## 6. Conclusión

El prototipo cumple su objetivo académico, pero no es apto para uso clínico: la población de los datos es limitada,
las arritmias S se pierden con frecuencia, sobre todo en pacientes nuevos, y la regla de fusión puede subestimar casos graves. Cualquier uso
real requeriría datos de la población objetivo, validación con médicos y aprobación ética e institucional.
