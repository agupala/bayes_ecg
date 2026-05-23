# Análisis de los Notebooks (Labs)

Este directorio contiene la secuencia de laboratorios interactivos (Jupyter Notebooks) diseñados para guiarte a través de todo el ciclo de vida del proyecto: desde la exploración de señales médicas hasta la puesta en producción de un modelo de Deep Learning.

A continuación tienes un resumen de lo que hace cada uno:

## 🟢 `01-physionet-exploration.ipynb` (Exploración Básica)

- **¿Qué hace?** Introduce las librerías base (`wfdb` y `neurokit2`). Enseña cómo descargar registros de PhysioNet, limpiar señales crudas y visualizar la diferencia entre un latido normal y uno con arritmia. También muestra cómo leer anotaciones de cardiólogos.

## 🟢 `02-normal-ecg-analysis.ipynb` (Análisis de Sujetos Normales)

- **¿Qué hace?** Sirve para entender cómo se ve la señal de un corazón sano. Descarga un registro de la base de datos `nsrdb` (Normal Sinus Rhythm Database), convierte la señal en una tabla de Pandas y grafica la onda normal.

## 🔴 `03-pathological-ecg-analysis.ipynb` (Análisis de Arritmias)

- **¿Qué hace?** Es la contraparte del Lab 02. Descarga datos de pacientes con arritmias para comparar visualmente cómo se altera la forma de la onda del ECG frente a un latido normal.

## 🏥 `04-ptb-12-lead-analysis.ipynb` (Análisis de 12 Derivaciones)

- **¿Qué hace?** Sube la complejidad analizando un ECG completo de 12 derivaciones usando la base de datos `ptbdb`. Extrae las derivaciones críticas (como II, III, aVF) que son fundamentales para detectar el **Síndrome de Bayés** (buscando anomalías en la onda P).

## 🫀 `05-ecg-bayes-simulator.ipynb` (Simulador de ECG - Síndrome de Bayés)

- **¿Qué hace?** Dado que es difícil conseguir miles de ejemplos reales del Síndrome de Bayés, este lab **simula matemáticamente** la señal usando funciones gaussianas. Permite modificar la onda P para hacerla ancha (Bayés de 1er grado) o bifásica (Bayés de 2do grado). Incluye un visor interactivo.

## 🧪 `06-synthetic-dataset-generator.ipynb` (Generador de Dataset Sintético)

- **¿Qué hace?** Toma el simulador del paso anterior y lo automatiza para crear un **dataset masivo** de datos sintéticos. Le inyecta "ruido clínico realista" (como movimiento o interferencia eléctrica) y variabilidad morfológica para evitar el sobreajuste de la IA.

## 🌲 `07-model-baseline-rf.ipynb` (Baseline Pro: Random Forest)

- **¿Qué hace?** Entrena el primer modelo de Machine Learning tradicional (Random Forest) para clasificar los ECGs. Realiza la división de datos (Train/Val/Test) y utiliza **MLflow** para guardar (trackear) las métricas del experimento.

## 🧠 `08-model-cnn-pytorch.ipynb` (Deep Learning: 1D-CNN)

- **¿Qué hace?** Pasa del Machine Learning tradicional a una **Red Neuronal Convolucional de 1 dimensión (1D-CNN)** usando PyTorch, diseñada específicamente para capturar patrones temporales en la onda P. Usa MLflow para el registro de entrenamientos.

## 🚀 `09-real-world-inference.ipynb` (Inferencia Final con ECG Reales)

- **¿Qué hace?** La prueba de fuego. Carga el modelo de IA ya entrenado y le inyecta **señales de ECG reales** (no sintéticas) de la base de datos PTB para probar su capacidad predictiva en un escenario del mundo real.

---

## Flujo de Trabajo Sugerido

1. **Entender los datos:** Labs 01 al 04.
2. **Generar datos de entrenamiento:** Labs 05 y 06.
3. **Entrenar modelos:** Labs 07 y 08.
4. **Prueba final en el mundo real:** Lab 09.
