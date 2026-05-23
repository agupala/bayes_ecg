"""
ecg_bayes_simulator.py
======================
Simulador de ECG sintético con soporte para:
  - ECG normal
  - Síndrome de Bayés 1er grado (onda P ancha)
  - Síndrome de Bayés 2do grado (onda P bifásica)

Incluye visualización interactiva y exportación a CSV/TXT.

Dependencias: numpy, matplotlib
  pip install numpy matplotlib
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, RadioButtons
import csv
import os


# ─────────────────────────────────────────────────────────────────────────────
# BLOQUE 1: PRIMITIVAS DE SEÑAL
# Cada onda del ECG se modela como una gaussiana (campana).
# Parámetros:
#   mu    → posición en el tiempo (cuándo ocurre la onda)
#   sigma → ancho de la campana (duración de la onda)
#   amp   → amplitud (voltaje pico de la onda)
# ─────────────────────────────────────────────────────────────────────────────

def gaussian(t, mu, sigma, amp):
    """Gaussiana centrada en mu, con ancho sigma y amplitud amp."""
    return amp * np.exp(-0.5 * ((t - mu) / sigma) ** 2)


# ─────────────────────────────────────────────────────────────────────────────
# BLOQUE 2: MORFOLOGÍA DE LA ONDA P
# La onda P es la firma del Síndrome de Bayés.
# En un ECG normal es una campana angosta y positiva.
# En Bayés 1°: se ensancha (>120ms) por conducción interauricular lenta.
# En Bayés 2°: se vuelve bifásica en II, III, aVF — primero positiva
#              (aurícula derecha) y luego negativa (aurícula izquierda
#              bloqueada que se activa tarde).
# ─────────────────────────────────────────────────────────────────────────────

def p_wave_normal(x, pr=0.16):
    """Onda P normal: campana única, angosta (~80ms)."""
    return gaussian(x, pr - 0.09, 0.022, 0.12)


def p_wave_bayes1(x, pr=0.16):
    """
    Bayés 1er grado: onda P ancha.
    El sigma pasa de 0.022 a 0.048 → la campana se ensancha
    simulando una conducción interauricular enlentecida.
    """
    return gaussian(x, pr - 0.09, 0.048, 0.12)


def p_wave_bayes2(x, pr=0.16):
    """
    Bayés 2do grado: onda P bifásica.
    Se suman dos gaussianas:
      - Componente positiva (temprana): aurícula derecha, se activa normal.
      - Componente negativa (tardía):   aurícula izquierda, bloqueada,
                                        se activa tarde y con voltaje invertido.
    Esto produce el patrón +/- característico en II, III, aVF.
    """
    comp_derecha   = gaussian(x, pr - 0.12, 0.022,  0.13)  # positiva, temprana
    comp_izquierda = gaussian(x, pr - 0.05, 0.025, -0.09)  # negativa, tardía
    return comp_derecha + comp_izquierda


def p_wave_selector(x, mode, lead, pr=0.16):
    """
    Elige la morfología de onda P según el modo y la derivación.
    En Bayés 2°, la bifásica solo aparece en II, III, aVF.
    En el resto de derivaciones se usa P ancha (Bayés 1°).
    """
    if mode == 'normal':
        return p_wave_normal(x, pr)
    elif mode == 'bayes1':
        return p_wave_bayes1(x, pr)
    elif mode == 'bayes2':
        # La bifásica es la "firma" diagnóstica — solo en inferiores
        if lead in ('II', 'III', 'aVF'):
            return p_wave_bayes2(x, pr)
        else:
            return p_wave_bayes1(x, pr)
    return p_wave_normal(x, pr)


# ─────────────────────────────────────────────────────────────────────────────
# BLOQUE 3: CONSTRUCCIÓN DE UN LATIDO COMPLETO
# Un latido = P + Q + R + S + T, cada uno es una gaussiana.
# El offset es la posición en el tiempo donde empieza ese latido.
# PR es el intervalo PR (tiempo desde inicio de P hasta inicio de QRS).
# ─────────────────────────────────────────────────────────────────────────────

def make_beat(t, offset, mode='normal', lead='II',
              R=0.90, T=0.28, S=-0.15, PR=0.16):
    """
    Construye un latido cardíaco completo para una derivación dada.

    Parámetros:
        t       → array de tiempo (segundos)
        offset  → cuándo empieza este latido (segundos)
        mode    → 'normal', 'bayes1' o 'bayes2'
        lead    → nombre de la derivación (ej: 'II', 'V1')
        R, T, S → amplitudes de las ondas R, T y S (en mV relativos)
        PR      → intervalo PR en segundos
    """
    x = t - offset  # tiempo relativo al inicio del latido

    p      = p_wave_selector(x, mode, lead, PR)     # onda P (variable según modo)
    q      = gaussian(x, PR - 0.015, 0.010, -0.07)  # onda Q (pequeña, negativa)
    r      = gaussian(x, PR,          0.018,  R)     # onda R (pico principal)
    s      = gaussian(x, PR + 0.025, 0.012,  S)     # onda S (negativa post-R)
    t_wave = gaussian(x, PR + 0.14,  0.040,  T)     # onda T (repolarización)

    return p + q + r + s + t_wave


# ─────────────────────────────────────────────────────────────────────────────
# BLOQUE 4: GENERACIÓN DE SEÑAL COMPLETA
# Repite el latido cada RR interval para simular varios segundos de ECG.
# RR interval = tiempo entre latidos (en seg). A 70 bpm → RR ≈ 0.857 s.
# ─────────────────────────────────────────────────────────────────────────────

def build_signal(t, mode='normal', lead='II', rr=0.85,
                 R=0.90, T=0.28, S=-0.15, PR=0.16):
    """
    Genera la señal ECG completa repitiendo latidos cada `rr` segundos.

    Parámetros:
        t    → array de tiempo (np.linspace)
        mode → modo de síndrome ('normal', 'bayes1', 'bayes2')
        lead → derivación a simular
        rr   → intervalo RR en segundos (frecuencia cardíaca)
        R, T, S, PR → parámetros morfológicos del latido
    """
    sig = np.zeros_like(t)
    n_beats = int(t[-1] / rr) + 1

    for b in range(n_beats):
        offset = b * rr + 0.15  # pequeño margen al inicio
        sig += make_beat(t, offset, mode=mode, lead=lead,
                         R=R, T=T, S=S, PR=PR)
    return sig


# ─────────────────────────────────────────────────────────────────────────────
# BLOQUE 5: PARÁMETROS POR DERIVACIÓN
# Cada derivación del ECG "ve" el corazón desde un ángulo distinto,
# por eso la amplitud de R, S y T varía entre derivaciones.
# Estos valores son aproximaciones fisiológicas razonables.
# ─────────────────────────────────────────────────────────────────────────────

LEAD_PARAMS = {
    'I':   dict(R=0.75, T=0.22, S=-0.12),
    'II':  dict(R=0.90, T=0.28, S=-0.15),
    'III': dict(R=0.60, T=0.18, S=-0.10),
    'aVR': dict(R=-0.70, T=-0.22, S=0.10),  # invertida (electrodo en brazo dcho)
    'aVL': dict(R=0.45, T=0.14, S=-0.08),
    'aVF': dict(R=0.65, T=0.20, S=-0.12),
    'V1':  dict(R=0.22, T=-0.10, S=-0.50),  # precordial derecha: R pequeña, S profunda
    'V2':  dict(R=0.32, T=0.10,  S=-0.45),
    'V3':  dict(R=0.55, T=0.18,  S=-0.30),
    'V4':  dict(R=0.80, T=0.25,  S=-0.18),
    'V5':  dict(R=0.88, T=0.26,  S=-0.10),
    'V6':  dict(R=0.72, T=0.22,  S=-0.07),
}

# Derivaciones más relevantes para observar el Síndrome de Bayés
LEADS_OF_INTEREST = ['I', 'II', 'III', 'aVF', 'V1', 'V6']


# ─────────────────────────────────────────────────────────────────────────────
# BLOQUE 6: VISUALIZACIÓN INTERACTIVA
# Muestra 6 derivaciones en paralelo con RadioButtons para cambiar el modo
# y un Slider para ajustar el intervalo PR.
# Las derivaciones inferiores (II, III, aVF) se resaltan en naranja
# cuando el modo es Bayés 2°, porque ahí se ve la P bifásica.
# ─────────────────────────────────────────────────────────────────────────────

def plot_interactive(fs=500, duration=4.0):
    """
    Abre una ventana matplotlib con el ECG interactivo.
    - RadioButtons: cambia entre normal / Bayés 1° / Bayés 2°
    - Slider PR: modifica el intervalo PR en tiempo real
    """
    t = np.linspace(0, duration, int(fs * duration))

    fig, axes = plt.subplots(len(LEADS_OF_INTEREST), 1,
                             figsize=(14, 9), sharex=True)
    plt.subplots_adjust(bottom=0.28, hspace=0.15)

    mode = ['bayes2']  # lista mutable para poder modificarla desde callbacks

    title_map = {
        'normal':  'ECG normal — onda P estrecha y monofásica',
        'bayes1':  'Bayés 1er grado — onda P ancha (>120ms)',
        'bayes2':  'Bayés 2do grado — onda P bifásica en II, III, aVF',
    }

    # Dibujamos cada derivación y guardamos referencia a la línea
    lines = {}
    for ax, lead in zip(axes, LEADS_OF_INTEREST):
        p = LEAD_PARAMS[lead]
        sig = build_signal(t, mode=mode[0], lead=lead, **p)
        color = '#c45a0a' if lead in ('II', 'III', 'aVF') else '#0f6e56'
        line, = ax.plot(t, sig, color=color, lw=1.3)
        lines[lead] = (line, ax, p)

        ax.set_ylabel(lead, rotation=0, labelpad=22, fontsize=10)
        ax.set_ylim(-1.3, 1.5)
        ax.axhline(0, color='gray', lw=0.4, ls='--')

        # Grid milimétrico: minor cada 40ms (1mm), major cada 200ms (5mm)
        ax.set_xticks(np.arange(0, duration, 0.04), minor=True)
        ax.set_xticks(np.arange(0, duration, 0.20))
        ax.grid(True, which='minor', color='#ffcccc', lw=0.3)
        ax.grid(True, which='major', color='#ff8888', lw=0.5)
        ax.tick_params(labelbottom=False)

    axes[-1].tick_params(labelbottom=True)
    axes[-1].set_xlabel("Tiempo (s)")
    fig.suptitle(title_map[mode[0]], fontsize=12, y=0.995)

    def refresh(PR=0.16):
        """Redibuja todas las derivaciones con el modo y PR actuales."""
        for lead, (line, ax, p) in lines.items():
            sig = build_signal(t, mode=mode[0], lead=lead, PR=PR, **p)
            line.set_ydata(sig)
            # Naranja en inferiores si Bayés 2°, verde en el resto
            color = '#c45a0a' if (
                mode[0] == 'bayes2' and lead in ('II', 'III', 'aVF')
            ) else '#0f6e56'
            line.set_color(color)
        fig.suptitle(title_map[mode[0]], fontsize=12, y=0.995)
        fig.canvas.draw_idle()

    # RadioButtons para seleccionar modo
    ax_radio = plt.axes([0.02, 0.05, 0.18, 0.15])
    radio = RadioButtons(ax_radio, ('normal', 'bayes1', 'bayes2'), active=2)

    def on_mode(label):
        mode[0] = label
        refresh(PR=sl_pr.val)

    radio.on_clicked(on_mode)

    # Slider para el intervalo PR
    ax_sl = plt.axes([0.28, 0.10, 0.60, 0.03])
    sl_pr = Slider(ax_sl, 'Intervalo PR (s)', 0.10, 0.28,
                   valinit=0.16, valstep=0.005)
    sl_pr.on_changed(lambda val: refresh(PR=val))

    plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# BLOQUE 7: GENERACIÓN DE DATASET PARA ML
# Genera N muestras sintéticas con variabilidad aleatoria controlada:
#   - Variación en amplitudes (R, T, S) → simula diferencias entre pacientes
#   - Variación en RR interval → distintas frecuencias cardíacas
#   - Variación en PR → distintos grados de conducción AV
#   - Ruido gaussiano → simula interferencia eléctrica real
# Etiquetas: 0=normal, 1=bayes1, 2=bayes2
# ─────────────────────────────────────────────────────────────────────────────

def generate_dataset(n_samples=300, fs=500, duration=4.0,
                     noise_std=0.02, leads=None):
    """
    Genera un dataset de ECGs sintéticos con etiquetas para ML.

    Parámetros:
        n_samples  → cantidad de registros a generar
        fs         → frecuencia de muestreo (Hz)
        duration   → duración de cada registro (segundos)
        noise_std  → desviación estándar del ruido gaussiano
        leads      → lista de derivaciones a usar (None = todas las de interés)

    Retorna:
        X → array (n_samples, n_features) — señal aplanada
        y → array (n_samples,)            — etiquetas 0/1/2
        t → array de tiempo
        feature_names → lista con nombres de cada columna (lead_sample_i)
    """
    if leads is None:
        leads = LEADS_OF_INTEREST

    t = np.linspace(0, duration, int(fs * duration))
    modes = ['normal', 'bayes1', 'bayes2']
    label_map = {m: i for i, m in enumerate(modes)}

    X, y = [], []

    for i in range(n_samples):
        mode = modes[i % 3]  # distribución balanceada entre clases

        # Variabilidad entre "pacientes"
        rr = np.random.uniform(0.70, 1.05)       # 57–86 bpm
        PR = np.random.uniform(0.13, 0.22)        # intervalo PR variable
        noise = np.random.normal(0, noise_std, len(t))

        sample_signals = []
        for lead in leads:
            p = LEAD_PARAMS[lead].copy()
            # Pequeña variación en amplitudes para cada muestra
            p['R'] += np.random.normal(0, 0.05)
            p['T'] += np.random.normal(0, 0.03)
            p['S'] += np.random.normal(0, 0.02)

            sig = build_signal(t, mode=mode, lead=lead, rr=rr, PR=PR, **p)
            sig += noise  # mismo ruido en todas las derivaciones (realista)
            sample_signals.append(sig)

        # Concatenamos todas las derivaciones en un solo vector de features
        X.append(np.concatenate(sample_signals))
        y.append(label_map[mode])

    # Nombres de features: lead_t000, lead_t001, ...
    feature_names = [
        f"{lead}_t{j:04d}"
        for lead in leads
        for j in range(len(t))
    ]

    return np.array(X), np.array(y), t, feature_names


# ─────────────────────────────────────────────────────────────────────────────
# BLOQUE 8: EXPORTACIÓN A CSV Y TXT
# CSV: formato tabular con header, apto para pandas, sklearn, etc.
# TXT: formato simple separado por espacios, útil para inspección rápida.
# ─────────────────────────────────────────────────────────────────────────────

def export_csv(X, y, feature_names, filepath='ecg_dataset.csv'):
    """
    Exporta el dataset a CSV.
    Columnas: label, lead_t0000, lead_t0001, ...
    La primera columna es la etiqueta (0=normal, 1=bayes1, 2=bayes2).
    """
    header = ['label'] + feature_names

    with open(filepath, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for xi, yi in zip(X, y):
            # Redondeamos a 5 decimales para no inflar el archivo
            writer.writerow([yi] + [round(v, 5) for v in xi])

    print(f"CSV guardado en: {os.path.abspath(filepath)}")
    print(f"  → {X.shape[0]} muestras, {X.shape[1]} features + 1 label")


def export_txt(X, y, filepath='ecg_dataset.txt'):
    """
    Exporta el dataset a TXT separado por espacios.
    Primera columna: etiqueta. Resto: señal.
    Útil para inspección manual o carga con np.loadtxt().
    """
    data = np.column_stack([y, X])
    np.savetxt(filepath, data, fmt='%.5f', delimiter=' ',
               header='label signal...')
    print(f"TXT guardado en: {os.path.abspath(filepath)}")


def export_single_ecg(mode='bayes2', lead='II', filepath=None,
                      fs=500, duration=4.0):
    """
    Exporta un único trazado ECG a CSV (útil para visualización externa).
    Columnas: time_s, amplitude_mV, label, mode, lead
    """
    t = np.linspace(0, duration, int(fs * duration))
    p = LEAD_PARAMS[lead]
    sig = build_signal(t, mode=mode, lead=lead, **p)

    if filepath is None:
        filepath = f'ecg_{mode}_{lead}.csv'

    label_map = {'normal': 0, 'bayes1': 1, 'bayes2': 2}

    with open(filepath, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['time_s', 'amplitude_mV', 'label', 'mode', 'lead'])
        for ti, si in zip(t, sig):
            writer.writerow([round(ti, 4), round(si, 5),
                             label_map[mode], mode, lead])

    print(f"ECG individual guardado en: {os.path.abspath(filepath)}")


# ─────────────────────────────────────────────────────────────────────────────
# BLOQUE 9: PUNTO DE ENTRADA
# Ejecuta todo en orden:
#   1. Genera dataset
#   2. Exporta a CSV y TXT
#   3. Exporta un ECG individual de ejemplo
#   4. Abre visualización interactiva
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':

    print("=== Generando dataset ===")
    X, y, t, feature_names = generate_dataset(
        n_samples=300,   # 100 por clase (balanceado)
        fs=500,
        duration=4.0,
        noise_std=0.02
    )
    print(f"Dataset generado: X={X.shape}, y={y.shape}")
    print(f"Clases: {dict(zip(*np.unique(y, return_counts=True)))}")
    # → {0: 100, 1: 100, 2: 100}

    print("\n=== Exportando archivos ===")
    export_csv(X, y, feature_names, filepath='ecg_dataset.csv')
    export_txt(X, y, filepath='ecg_dataset.txt')
    export_single_ecg(mode='bayes2', lead='II', filepath='ecg_bayes2_II.csv')
    export_single_ecg(mode='normal', lead='II', filepath='ecg_normal_II.csv')

    print("\n=== Abriendo visualización interactiva ===")
    print("Controles:")
    print("  • RadioButtons (izquierda): cambia entre normal / bayes1 / bayes2")
    print("  • Slider PR: ajusta el intervalo PR en tiempo real")
    print("  • Naranja = derivaciones con P bifásica (II, III, aVF en Bayés 2°)")
    plot_interactive(fs=500, duration=4.0)
