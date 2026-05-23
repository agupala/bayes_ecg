import os
import pandas as pd
import numpy as np
import neurokit2 as nk

# Ruta al directorio que contiene los archivos CSV
dir_path = 'datos'

# Inicializar contador de archivos procesados
file_count = 0

# Inicializar una lista para almacenar todas las señales
all_signals = []

# Función para normalizar la señal
def normalize_signal(signal):
    min_val = np.min(signal)
    max_val = np.max(signal)
    return (signal - min_val) / (max_val - min_val)

# Recorrer la carpeta y cargar los archivos CSV
for root, dirs, files in os.walk(dir_path):
    for filename in files:
        if filename.endswith('.csv'):
            try:
                file_path = os.path.join(root, filename)
                ecg_signal_completa = pd.read_csv(file_path, sep=';')
                ecg_signal = ecg_signal_completa.iloc[:, 1]

                # Convertir a valores numéricos
                ecg_signal_numeric = pd.to_numeric(ecg_signal.str.replace(',', '.'), errors='coerce')

                # Filtrar la señal
                butter = nk.signal_filter(ecg_signal_numeric, sampling_rate=500, lowcut=0.5, highcut=40, method="butterworth", order=20)
                bessel = nk.signal_filter(butter, sampling_rate=500, lowcut=0.5, highcut=30, method="bessel", order=10)

                # Normalizar la señal 
                normalized_signal = normalize_signal(bessel)

                # Añadir la señal normalizada a la lista
                all_signals.append(normalized_signal)

                file_count += 1

            except Exception as e:
                print(f"Error al procesar el archivo {filename}: {str(e)}")

# Crear un DataFrame con todas las señales
df = pd.DataFrame(all_signals)
df = df.T

# Guardar todas las señales normalizadas en un archivo CSV
output_file = 'prueba.csv'
df.to_csv(output_file, index=False, header=False, sep=";")

print(f"Se han procesado {file_count} archivos.")
print(f"Las señales se han guardado en {output_file}")