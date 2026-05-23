import pandas as pd
import matplotlib.pyplot as plt
import neurokit2 as nk

# Cargar el archivo CSV
df = pd.read_csv('todas_filtradas.csv', sep=";")

# Obtener los nombres de las columnas (señales)
señales = df.columns.tolist()

# Cantidad de señales
#señales = señales[:100]
num_señales = len(señales)

# Cantidad de picos P (Comentar la linea de abajo para usar todas las ondas p)
#num_picos_p = 5

# Diccionario para almacenar las ondas P de cada señal
ondas_p_dict = {}

for i, señal in enumerate(señales):
    _, rpeaks = nk.ecg_peaks(df[señal], sampling_rate=500)
    signals, waves_peak = nk.ecg_delineate(df[señal], rpeaks, sampling_rate=500, method="dwt")

    p_peaks = waves_peak['ECG_P_Peaks']
    # Lista para almacenar las ondas P de la señal actual
    ondas_p_lista = []

    for j, p_peak in enumerate(p_peaks):
        if pd.notna(p_peak):
            start_idx = int(p_peak) - 30
            end_idx = int(p_peak) + 30

            # Extraer la onda P
            onda_p = df[señal][start_idx:end_idx].values

            # Añadir la onda P a la lista de la señal actual
            ondas_p_lista.append(onda_p)

    # Guardar la lista de ondas P en el diccionario
    ondas_p_dict[señal] = ondas_p_lista

# Convertir el diccionario en un DataFrame
df = pd.DataFrame(dict([(k, pd.Series(v)) for k, v in ondas_p_dict.items()]))

# Guardar en un archivo CSV
output_file = 'ondasP.csv'
df.to_csv(output_file, index=False, header=False, sep=";")
print(f"Las señales se han guardado en {output_file}")