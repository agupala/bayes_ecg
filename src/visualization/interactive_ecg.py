import os
import wfdb
import numpy as np
import matplotlib.pyplot as plt
import neurokit2 as nk
import ipywidgets as widgets
from IPython.display import display, clear_output

DATA_DIR = '../data'
os.makedirs(DATA_DIR, exist_ok=True)

def download_and_load(db, record_id, minutes=1):
    max_samples = minutes * 60 * 1000 
    wfdb.dl_database(db, dl_dir=DATA_DIR, records=[record_id], overwrite=False)
    return wfdb.rdrecord(os.path.join(DATA_DIR, record_id), sampto=max_samples)

def clean_ecg(signal, fs):
    return nk.ecg_clean(signal, sampling_rate=fs, method="neurokit")

def view_interactive_ecg(db_code, db_label, fallback_records):
    """
    Crea un visor interactivo para una base de datos específica en Jupyter.
    db_code: 'nsrdb' (Sanos) o 'mitdb' (Arritmias)
    db_label: Etiqueta para el título del gráfico
    fallback_records: Lista de respaldo por si falla la conexión a internet
    """
    try:
        records = wfdb.get_record_list(db_code)
    except:
        records = fallback_records

    record_dropdown = widgets.Dropdown(options=records, description='Paciente ID:')
    # Agregamos un control deslizante (slider) para elegir cuántos segundos ver
    seconds_slider = widgets.IntSlider(min=1, max=15, step=1, value=3, description='Segundos:')
    out = widgets.Output()

    def on_change(change=None):
        record_id = record_dropdown.value
        sec = seconds_slider.value
        with out:
            clear_output(wait=True)
            print(f"Cargando paciente {record_id} de {db_code} ({sec} segundos)...")
            try:
                rec = download_and_load(db_code, record_id, minutes=1)
                sig = rec.p_signal[:, 0]
                clean = clean_ecg(sig, rec.fs)
                
                clear_output(wait=True)
                fig, ax = plt.subplots(figsize=(10, 4))
                ax.plot(sig[: rec.fs * sec], label='Cruda (Sucia)', color='lightgrey', alpha=0.7)
                ax.plot(clean[: rec.fs * sec], label='Filtrada (Limpia)', color='red', linewidth=1.5)
                ax.set_title(f"Paciente: {record_id} ({db_label}) - Primeros {sec} segundos")
                ax.set_xlabel("Muestras")
                ax.set_ylabel("Voltaje (mV)")
                ax.legend(loc='upper right')
                plt.show()
            except Exception as e:
                clear_output(wait=True)
                print(f"Error al cargar el paciente {record_id}: {str(e)}")

    record_dropdown.observe(on_change, names='value')
    seconds_slider.observe(on_change, names='value')
    
    # Mostrar la UI con ambos controles y disparar la primera carga
    ui = widgets.HBox([record_dropdown, seconds_slider])
    display(ui, out)
    on_change()
