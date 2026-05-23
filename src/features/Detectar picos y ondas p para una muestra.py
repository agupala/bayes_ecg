import neurokit2 as nk
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import csv
from scipy.signal import find_peaks

# Compara la potencia de la señal con la potencia del ruido
"""El SNR es una métrica que compara el nivel de la señal
útil con el nivel del ruido. Un SNR más alto indica una señal más limpia."""
def calculate_snr(signal, noise):
    signal_power = np.mean(signal ** 2)
    noise_power = np.mean(noise ** 2)
    snr = 10 * np.log10(signal_power / noise_power)
    return snr

"""El MSE mide la diferencia promedio al cuadrado entre los valores
de la señal original (sin ruido) y la señal limpiada.
Un MSE más bajo indica una señal más limpia."""
def calculate_mse(original_signal, cleaned_signal):
    mse = np.mean((original_signal - cleaned_signal) ** 2)
    return mse

ecg_signal_completa = pd.read_csv('drive/MyDrive/UTN/Bayes/rec_1_01.csv', sep=';')
ecg_signal = ecg_signal_completa.iloc[:, 1]

# Convierte la columna a tipo numérico
ecg_signal_numeric = pd.to_numeric(ecg_signal.str.replace(',', '.'), errors='coerce')

ecg_filtrada = nk.signal_filter(ecg_signal_numeric, sampling_rate=500, lowcut=0.05, highcut=40, method="butterworth", order=20)

signals2 = pd.DataFrame({
    "Raw": ecg_signal_numeric,
    "Butterworth_20": ecg_filtrada,
    "Butter_20 + Bessel_10": nk.signal_filter(ecg_filtrada, sampling_rate=500, lowcut=0.05, highcut=40, method="bessel", order = 10),
    #Algunos filtros introducen cambios en la fase de la señal. Esto puede causar desplazamientos en la amplitud, especialmente a
    #frecuencias más altas. A frecuencias más altas, el ruido y la distorsión pueden volverse más prominentes. Esto también afectaría la amplitud.
    })

signals2.plot(subplots=True, figsize=(100, 30))

for column in signals2.columns[0:]:

    # Extraer las ubicaciones de los picos P
    _, rpeaks = nk.ecg_peaks(signals2[column], sampling_rate=500)
    signals, waves_peak = nk.ecg_delineate(signals2[column], rpeaks, sampling_rate=500, method="dwt")
    ppeaks = waves_peak['ECG_P_Peaks']

    # Calcular metricas
    mse = calculate_mse(ecg_signal_numeric, signals2[column])
    entropy = nk.entropy_shannon(signal=signals2[column].values, base=2)
    noise = ecg_signal_numeric - signals2[column]
    snr = calculate_snr(ecg_signal_numeric, noise)
    print(f"{column}: MSE = {mse:.4}, Entropy = {entropy[0]:.4}, SNR = {snr:.4}")
    peaks, _ = find_peaks(signals2[column], height=0)

    print(f"Cantidad de picos: {len(peaks)}")
    print(f"Cantidad de ondas P: {len(ppeaks)}")