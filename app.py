# app.py
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from scipy.signal import butter, filtfilt, find_peaks
import io

# === PARAMETRI DEFAULT ===
DEFAULT_FS = 60.0
DEFAULT_LOWCUT = 0.5
DEFAULT_HIGHCUT = 3.0
DEFAULT_SOGLIA_MIN = -1.7
DEFAULT_MIN_SEP_TIME = 0.45
DEFAULT_TEMPO_RANGE = 0.735

# === FUNZIONI ===
def butter_bandpass(lowcut, highcut, fs, order=4):
    nyq = 0.5 * fs
    b, a = butter(order, [lowcut/nyq, highcut/nyq], btype='band')
    return b, a

def trova_minimi(signal, soglia, fs, min_sep_time):
    all_min, _ = find_peaks(-signal)
    valid = [i for i in all_min if signal[i] < soglia]
    result = []
    if valid:
        cluster = [valid[0]]
        for idx in valid[1:]:
            if (idx - cluster[-1]) < min_sep_time * fs:
                cluster.append(idx)
            else:
                result.append(min(cluster, key=lambda i: signal[i]))
                cluster = [idx]
        result.append(min(cluster, key=lambda i: signal[i]))
    return np.array(result)

def trova_picchi_massimi(signal, min_indices):
    if len(min_indices) > 1:
        return np.array([min_indices[i] + np.argmax(signal[min_indices[i]:min_indices[i+1]+1])
                         for i in range(len(min_indices)-1)])
    else:
        return np.array([])

def affina_indici(indices, times, signal, t_range, mode='max'):
    refined = []
    for idx in indices:
        t0 = times[idx]
        mask = (times >= t0 - t_range) & (times <= t0 + t_range)
        idxs = np.where(mask)[0]
        if len(idxs):
            sel = np.argmax(signal[idxs]) if mode == 'max' else np.argmin(signal[idxs])
            refined.append(idxs[sel])
    return np.array(refined)

# === STREAMLIT APP ===
st.set_page_config(layout="wide")
st.title("📊 App interattiva — Analisi Segnale Accelerometrico")

st.markdown("Carica il tuo file Excel (.xlsx) con colonne **SampleTimeFine** (microsecondi) e **Acc_X**.")

uploaded_file = st.file_uploader("Carica file Excel", type=["xlsx"])

st.sidebar.header("Parametri globali")
fs = st.sidebar.number_input("Frequenza di campionamento (FS)", value=float(DEFAULT_FS))
lowcut = st.sidebar.number_input("Lowcut (Hz)", value=float(DEFAULT_LOWCUT))
highcut = st.sidebar.number_input("Highcut (Hz)", value=float(DEFAULT_HIGHCUT))
soglia_min = st.sidebar.slider("Soglia per minimi (SOGLIA_MIN)", -10.0, 0.0, float(DEFAULT_SOGLIA_MIN), 0.1)
min_sep_time = st.sidebar.number_input("Min separation time (s)", value=float(DEFAULT_MIN_SEP_TIME))
tempo_range = st.sidebar.number_input("Window tempo per affinamento (s)", value=float(DEFAULT_TEMPO_RANGE))

if uploaded_file is not None:
    try:
        df = pd.read_excel(uploaded_file)
    except Exception as e:
        st.error(f"Errore caricamento file Excel: {e}")
        st.stop()

    # Controlli colonne
    required = ['SampleTimeFine', 'Acc_X']
    if not all(c in df.columns for c in required):
        st.error(f"Il file deve contenere queste colonne: {required}. Colonne trovate: {list(df.columns)}")
        st.stop()

    # crea vettore tempo (assume SampleTimeFine in microsecondi)
    df = df.reset_index(drop=True)
    df['Time'] = (df['SampleTimeFine'] - df['SampleTimeFine'].iloc[0]) / 1e6

    st.subheader("Anteprima dati")
    st.dataframe(df.head())

    # range tempo disponibile (per aiutare utente a scegliere START/END)
    t_min, t_max = float(df['Time'].min()), float(df['Time'].max())
    st.sidebar.markdown(f"**Intervallo tempo dati**: {t_min:.3f} s — {t_max:.3f} s")

    # Segmento di analisi (parametri utente)
    st.sidebar.header("Segmento da analizzare")
    start_time = st.sidebar.number_input("Start time (s)", value=float(max(0.0, t_min)), min_value=float(t_min), max_value=float(t_max))
    end_time = st.sidebar.number_input("End time (s)", value=float(min(t_max, t_min + 20.0)), min_value=float(t_min), max_value=float(t_max))

    if start_time >= end_time:
        st.error("Imposta un END time maggiore dello START time.")
        st.stop()

    # FILTRO: applichiamolo all'intera serie (meno rischio di padlen error)
    try:
        b, a = butter_bandpass(lowcut, highcut, fs)
        df['Acc_X_filt'] = filtfilt(b, a, df['Acc_X'].values)
        filter_ok = True
    except Exception as e:
        st.warning(f"Attenzione: filtro bandpass non applicato (filfilt) - {e}\nVerrà usato un filtro semplice di fallback (moving average).")
        # fallback per evitare crash
        window = int(max(3, round(fs*0.1)))  # finestra ~0.1s
        df['Acc_X_filt'] = np.convolve(df['Acc_X'].values, np.ones(window)/window, mode='same')
        filter_ok = False

    # SELEZIONE SEGMENTO
    segment = df[(df['Time'] >= start_time) & (df['Time'] <= end_time)].copy()
    if segment.shape[0] == 0:
        st.error("Segmento vuoto: scegli un intervallo diverso.")
        st.stop()

    t = segment['Time'].values
    raw = segment['Acc_X'].values
    filt = segment['Acc_X_filt'].values

    # Trova minimi, picchi e affina
    min_idx = trova_minimi(filt, soglia_min, fs, min_sep_time)
    max_idx = trova_picchi_massimi(filt, min_idx)
    min_aff = affina_indici(min_idx, t, raw, tempo_range, mode='min') if len(min_idx) else np.array([])
    max_aff = affina_indici(max_idx, t, raw, tempo_range, mode='max') if len(max_idx) else np.array([])

    # --- GRAFICI (mostriamo Originale, Filtrato, Segmento comparativo e finali)
    st.subheader("Grafici")

    # 1) Segnale originale completo (piccolo preview)
    fig1, ax1 = plt.subplots(figsize=(10,3))
    ax1.plot(df['Time'], df['Acc_X'], alpha=0.6)
    ax1.set_title("Segnale originale (anteprima)")
    ax1.set_xlabel("Tempo (s)")
    ax1.set_ylabel("Acc_X")
    ax1.grid(True)
    st.pyplot(fig1)
    plt.close(fig1)

    # 2) Segnale filtrato completo (anteprima)
    fig2, ax2 = plt.subplots(figsize=(10,3))
    ax2.plot(df['Time'], df['Acc_X_filt'], alpha=0.8)
    ax2.set_title(f"Segnale filtrato (low={lowcut} Hz, high={highcut} Hz) - {'OK' if filter_ok else 'fallback'}")
    ax2.set_xlabel("Tempo (s)")
    ax2.set_ylabel("Acc_X_filt")
    ax2.grid(True)
    st.pyplot(fig2)
    plt.close(fig2)

    # 3) Segmento: originale vs filtrato
    fig3, ax3 = plt.subplots(figsize=(10,4))
    ax3.plot(t, raw, color='gray', alpha=0.6, label='Originale')
    ax3.plot(t, filt, color='blue', label='Filtrato')
    ax3.set_title("Segmento: originale vs filtrato")
    ax3.set_xlabel("Tempo (s)")
    ax3.legend()
    ax3.grid(True)
    st.pyplot(fig3)
    plt.close(fig3)

    # 4) Segmento filtrato con minimi/picchi
    fig4, ax4 = plt.subplots(figsize=(10,4))
    ax4.plot(t, filt, label='Filtrato', color='tab:blue')
    if len(min_idx):
        ax4.scatter(t[min_idx], filt[min_idx], color='green', marker='x', s=60, label='Minimi (raw detect)')
    if len(max_idx):
        ax4.scatter(t[max_idx], filt[max_idx], color='orange', marker='o', s=60, label='Picchi (raw detect)')
    ax4.set_title("Minimi/Picchi sul segnale filtrato")
    ax4.set_xlabel("Tempo (s)")
    ax4.legend()
    ax4.grid(True)
    st.pyplot(fig4)
    plt.close(fig4)

    # 5) Segmento grezzo con minimi/picchi affinati
    fig5, ax5 = plt.subplots(figsize=(10,4))
    ax5.plot(t, raw, label='Originale', alpha=0.6)
    if len(min_aff):
        ax5.scatter(t[min_aff], raw[min_aff], color='green', marker='x', s=80, label='Minimi affinati')
    if len(max_aff):
        ax5.scatter(t[max_aff], raw[max_aff], color='red', marker='o', s=80, label='Picchi affinati')
    ax5.set_title("Segmento grezzo con punti affinati")
    ax5.set_xlabel("Tempo (s)")
    ax5.legend()
    ax5.grid(True)
    st.pyplot(fig5)
    plt.close(fig5)

    # --- Risultati finali e download
    st.subheader("Risultati finali")
    if len(max_aff) == 0:
        st.warning("⚠️ Nessun picco affinato trovato nel segmento selezionato. Prova a variare i parametri (soglia, finestra, range tempo).")
    else:
        t0 = t[max_aff[0]]
        df_finale = pd.DataFrame({
            'Tempo_zero': (t[max_aff] - t0),
            'Accelerazione': raw[max_aff],
            'Indice_segmento': max_aff
        }).drop_duplicates(subset='Tempo_zero').reset_index(drop=True)

        st.write("Anteprima dei picchi trovati:")
        st.dataframe(df_finale)

        # Esporta in Excel in memoria e fornisci pulsante download
        towrite = io.BytesIO()
        with pd.ExcelWriter(towrite, engine='openpyxl') as writer:
            df_finale.to_excel(writer, index=False, sheet_name='Risultati')
        towrite.seek(0)

        st.download_button(
            label="⬇️ Scarica risultati (Excel)",
            data=towrite,
            file_name="risultati_segnale.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )

st.sidebar.markdown("---")
st.sidebar.write("Quando vuoi chiudere l'app: Ctrl+C nel terminale dove l'hai lanciata.")