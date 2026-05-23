import pandas as pd
import matplotlib.pyplot as plt
import neurokit2 as nk

# Cargar el archivo CSV
df = pd.read_csv('drive/MyDrive/UTN/Bayes/todas_filtradas.csv', sep=";")

# Obtener los nombres de las columnas (señales)
señales = df.columns.tolist()

# Cantidad de señales
señales = señales[:100]
num_señales = len(señales)

# Cantidad de picos P
num_picos_p = 5

# Crear la grafica
fig, axs = plt.subplots(num_señales, num_picos_p, figsize=(3*num_picos_p, 3*num_señales))

for i, señal in enumerate(señales):
    _, rpeaks = nk.ecg_peaks(df[señal], sampling_rate=500)
    signals, waves_peak = nk.ecg_delineate(df[señal], rpeaks, sampling_rate=500, method="dwt")

    p_peaks = waves_peak['ECG_P_Peaks'][:num_picos_p]

    for j, p_peak in enumerate(p_peaks):
        if pd.notna(p_peak):
            start_idx = int(p_peak) - 30
            end_idx = int(p_peak) + 30

        axs[i, j].plot(df[señal][start_idx:end_idx])
        axs[i, j].set_title(f'Señal {señal} - pico P {j+1}')
        axs[i, j].set_xlabel('Muestras')
        axs[i, j].set_ylabel('Amplitud')

plt.tight_layout()
plt.show()