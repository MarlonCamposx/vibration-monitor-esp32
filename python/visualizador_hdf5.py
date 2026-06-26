"""
============================================================
 Visualizador de arquivos HDF5 gerados pelo dashboard de vibração
============================================================

 DEPENDÊNCIAS:
   pip install h5py numpy matplotlib scipy
============================================================
"""

import h5py
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.signal import butter, sosfiltfilt, detrend
import glob
import os
import sys

# ============================================================
# =================== CONFIGURAÇÃO ===========================
# ============================================================

PASTA_DADOS = os.environ.get(
    "DADOS_VIBRACAO_DIR",
    os.path.join(os.path.expanduser("~"), "Downloads", "dados_vibracao"),
)

DEFAULT_BAND        = (10.0, 1500.0)
DEFAULT_ISO_LIMITS  = (2.3, 4.5, 7.1)          # ISO 20816: A<2.3 | B<4.5 | C<7.1 | D≥7.1
DEFAULT_SAMPLE_RATE = 3200

G_TO_MS2             = 9.80665
SENSOR_RANGE_G       = 16                       
OUTLIER_MARGIN       = 1.01                     
REMOVE_OUTLIERS     = True                     
FULL_SCALE_MS2       = SENSOR_RANGE_G * G_TO_MS2   

# ============================================================
# =================== REJEIÇÃO DE OUTLIERS ===================
# ============================================================
def remove_outliers(sinal, limite_ms2):
    s = np.asarray(sinal, dtype=np.float64).copy()
    ruim = np.abs(s) > limite_ms2
    n = int(ruim.sum())
    if 0 < n < len(s):
        idx = np.arange(len(s))
        s[ruim] = np.interp(idx[ruim], idx[~ruim], s[~ruim])
    return s, n

# ============================================================
# =================== CARREGAMENTO ===========================
# ============================================================
def carregar_h5(caminho):
    with h5py.File(caminho, "r") as hf:
        g  = hf["vibration"]
        ax = g["ax"][:]
        ay = g["ay"][:]
        az = g["az"][:]
        ts = g["timestamps_us"][:].astype(np.float64)   
        sr = int(g.attrs.get("sample_rate_hz", DEFAULT_SAMPLE_RATE))

        band = g.attrs.get("filter_band_hz", DEFAULT_BAND)
        low, high = float(band[0]), float(band[1])
        iso_limits = tuple(float(x) for x in
                           g.attrs.get("iso_zone_limits_mms", DEFAULT_ISO_LIMITS))

    print(f"\nArquivo: {os.path.basename(caminho)}")
    print(f"  Amostras: {len(ax)} | Sample rate: {sr} Hz | Duração: {len(ax)/sr:.1f}s")
    print(f"  Banda: {low:.0f}–{high:.0f} Hz | Limiares ISO: {iso_limits} mm/s")

    if REMOVE_OUTLIERS:
        lim = FULL_SCALE_MS2 * OUTLIER_MARGIN
        total = 0
        for nome, vetor in (("AX", ax), ("AY", ay), ("AZ", az)):
            limpo, n = remove_outliers(vetor, lim)
            if nome == "AX":   ax = limpo
            elif nome == "AY": ay = limpo
            else:              az = limpo
            total += n
            if n:
                print(f"  [outliers] {nome}: {n} amostra(s) > ±{SENSOR_RANGE_G}g "
                      f"({FULL_SCALE_MS2:.0f} m/s²) corrigida(s) por interpolação")
        if total == 0:
            print(f"  [outliers] nenhum acima de ±{SENSOR_RANGE_G}g — dados limpos")

    return ax, ay, az, ts, sr, low, high, iso_limits

# ============================================================
# ======================== MEDIÇÃO  ==========================
# ============================================================
def velocity_rms_iso(accel_ms2, sr, low, high):

    n = len(accel_ms2)
    a = accel_ms2 - np.mean(accel_ms2)
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    spectrum = np.fft.rfft(a)
    velocity = np.zeros_like(spectrum)
    band = (freqs >= low) & (freqs <= high)
    velocity[band] = spectrum[band] / (1j * 2.0 * np.pi * freqs[band])
    v = np.fft.irfft(velocity, n)
    return float(np.sqrt(np.mean(v * v)) * 1000.0)

def espectro_velocidade(accel_ms2, sr, low, high):

    n = len(accel_ms2)
    sos = butter(4, [low / (sr / 2), high / (sr / 2)], btype="band", output="sos")
    window = np.hanning(n)
    amp_scale = np.sqrt(2) / np.sum(window)

    signal = detrend(accel_ms2, type="constant")
    signal = sosfiltfilt(sos, signal)
    accel_spec = np.abs(np.fft.rfft(signal * window)) * amp_scale

    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    vel_spec = np.zeros_like(accel_spec)
    nz = freqs > 1e-6
    vel_spec[nz] = accel_spec[nz] / (2.0 * np.pi * freqs[nz]) * 1000.0

    mask = (freqs >= low) & (freqs <= high)
    f_band, v_band = freqs[mask], vel_spec[mask]
    freq_dom = float(f_band[np.argmax(v_band)]) if len(v_band) > 0 else 0.0
    return f_band, v_band, freq_dom

# ============================================================
# =================== MÉTRICAS / ISO =========================
# ============================================================
def iso_zona(vel_rms, limits):
    a, b, c = limits
    if   vel_rms < a: return "A — Excelente", "#2ecc71"
    elif vel_rms < b: return "B — Aceitável", "#f1c40f"
    elif vel_rms < c: return "C — Alerta",    "#e67e22"
    else:             return "D — Crítico",   "#e74c3c"

def metricas(sinal, sr, low, high, limits, nome):
    vel_rms = velocity_rms_iso(sinal, sr, low, high)
    f, vsp, freq_dom = espectro_velocidade(sinal, sr, low, high)
    zona, _ = iso_zona(vel_rms, limits)
    print(f"  {nome}: Vel RMS={vel_rms:.3f} mm/s | Freq Dom={freq_dom:.1f} Hz | ISO {zona}")
    return f, vsp, vel_rms, freq_dom

# ============================================================
# =================== PLOT PRINCIPAL =========================
# ============================================================
def plotar(ax_s, ay_s, az_s, ts, sr, low, high, limits, titulo):
    t = (ts - ts[0]) / 1_000_000.0   

    dados = {"AX": ax_s, "AY": ay_s, "AZ": az_s}
    cores = {"AX": "#e74c3c", "AY": "#2ecc71", "AZ": "#3498db"}

    fig = plt.figure(figsize=(13, 10), facecolor="#1a1a2e")
    fig.suptitle(titulo, color="white", fontsize=13, y=0.98)
    gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.35)

    print("\nMétricas calculadas:")

    for i, (nome, sinal) in enumerate(dados.items()):
        cor = cores[nome]
        freqs, vsp, vel_rms, freq_dom = metricas(sinal, sr, low, high, limits, nome)
        zona_nome, zona_cor = iso_zona(vel_rms, limits)

        # ── Coluna 1: Sinal no tempo (completo) ─────────────────
        ax_t = fig.add_subplot(gs[i, 0])
        ax_t.plot(t, sinal, color=cor, linewidth=0.4, alpha=0.8)
        ax_t.set_facecolor("#0d1117")
        ax_t.set_title(f"{nome} — Tempo (m/s²)", color="white", fontsize=9)
        ax_t.set_xlabel("Tempo (s)", color="#aaaaaa", fontsize=7)
        ax_t.set_ylabel("m/s²",      color="#aaaaaa", fontsize=7)
        ax_t.tick_params(colors="#888888", labelsize=7)
        for spine in ax_t.spines.values():
            spine.set_edgecolor("#333333")

        # ── Coluna 2: Espectro de velocidade ────────────────────
        ax_f = fig.add_subplot(gs[i, 1])
        ax_f.fill_between(freqs, vsp, alpha=0.4, color=cor)
        ax_f.plot(freqs, vsp, color=cor, linewidth=0.8)
        ax_f.axvline(freq_dom, color="white", linewidth=0.8,
                     linestyle="--", alpha=0.6, label=f"Dom: {freq_dom:.1f} Hz")
        ax_f.set_facecolor("#0d1117")
        ax_f.set_title(f"{nome} — Vel (mm/s RMS/bin)", color="white", fontsize=9)
        ax_f.set_xlabel("Frequência (Hz)", color="#aaaaaa", fontsize=7)
        ax_f.set_ylabel("mm/s",            color="#aaaaaa", fontsize=7)
        ax_f.set_xlim(0, 1000)
        ax_f.tick_params(colors="#888888", labelsize=7)
        ax_f.legend(fontsize=7, labelcolor="white",
                    facecolor="#1a1a2e", edgecolor="#333333")
        for spine in ax_f.spines.values():
            spine.set_edgecolor("#333333")

        ax_f.text(0.98, 0.95,
                  f"Vel RMS: {vel_rms:.3f} mm/s\nISO {zona_nome}",
                  transform=ax_f.transAxes, fontsize=8,
                  color=zona_cor, ha="right", va="top",
                  bbox=dict(facecolor="#0d1117", edgecolor=zona_cor,
                            boxstyle="round,pad=0.3", alpha=0.8))

    a, b, c = limits
    fig.text(0.5, 0.01,
             f"ISO 20816 — Zonas: A < {a} | B < {b} | C < {c} | D ≥ {c}  (mm/s RMS)",
             ha="center", color="#888888", fontsize=8)

    plt.show()

# ============================================================
# =================== PLOT COMPARATIVO =======================
# ============================================================
def plotar_comparativo(arquivos):
    if len(arquivos) < 2:
        print("Comparativo requer ao menos 2 arquivos.")
        return

    fig, axes = plt.subplots(3, 1, figsize=(14, 8), facecolor="#1a1a2e", sharex=True)
    fig.suptitle("Tendência temporal — Vel RMS por arquivo", color="white", fontsize=12)
    cores = {"AX": "#e74c3c", "AY": "#2ecc71", "AZ": "#3498db"}
    eixos_dados = {"AX": [], "AY": [], "AZ": []}
    labels = []
    limits_ref = DEFAULT_ISO_LIMITS

    for caminho in sorted(arquivos):
        try:
            ax_s, ay_s, az_s, ts, sr, low, high, limits = carregar_h5(caminho)
            limits_ref = limits
        except Exception as e:
            print(f"Erro ao carregar {caminho}: {e}")
            continue

        labels.append(os.path.basename(caminho).replace("vib_", "").replace(".h5", ""))
        for nome, sinal in zip(["AX", "AY", "AZ"], [ax_s, ay_s, az_s]):
            eixos_dados[nome].append(velocity_rms_iso(sinal, sr, low, high))

    a, b, c = limits_ref
    for ax_plot, (nome, valores) in zip(axes, eixos_dados.items()):
        cor = cores[nome]
        ax_plot.plot(range(len(valores)), valores, "o-", color=cor,
                     linewidth=1.5, markersize=5)
        ax_plot.axhline(a, color="#2ecc71", linewidth=0.8, linestyle="--", alpha=0.6)
        ax_plot.axhline(b, color="#f1c40f", linewidth=0.8, linestyle="--", alpha=0.6)
        ax_plot.axhline(c, color="#e67e22", linewidth=0.8, linestyle="--", alpha=0.6)
        ax_plot.set_facecolor("#0d1117")
        ax_plot.set_ylabel(f"{nome}\nmm/s", color="#aaaaaa", fontsize=8)
        ax_plot.tick_params(colors="#888888", labelsize=7)
        for spine in ax_plot.spines.values():
            spine.set_edgecolor("#333333")

    axes[-1].set_xticks(range(len(labels)))
    axes[-1].set_xticklabels(labels, rotation=30, ha="right",
                              color="#aaaaaa", fontsize=7)
    plt.tight_layout()
    plt.show()

# ============================================================
# =================== EXECUÇÃO ===============================
# ============================================================
if __name__ == "__main__":
    arquivos = sorted(glob.glob(os.path.join(PASTA_DADOS, "*.h5")))

    if not arquivos:
        print(f"Nenhum arquivo .h5 encontrado em '{PASTA_DADOS}'.")
        sys.exit(1)

    print("=" * 55)
    print("  Visualizador HDF5 — Vibração ISO 20816")
    print("=" * 55)
    print(f"  Pasta  : {os.path.abspath(PASTA_DADOS)}")
    print(f"  Arquivos encontrados: {len(arquivos)}")
    print("=" * 55)

    for caminho in arquivos:
        try:
            ax_s, ay_s, az_s, ts, sr, low, high, limits = carregar_h5(caminho)
            titulo = f"Análise — {os.path.basename(caminho)}"
            plotar(ax_s, ay_s, az_s, ts, sr, low, high, limits, titulo)
        except Exception as e:
            print(f"[ERRO] {os.path.basename(caminho)}: {e}")

    if len(arquivos) >= 2:
        print("\nGerando gráfico de tendência temporal...")
        plotar_comparativo(arquivos)
    else:
        print("\n(Tendência temporal requer ao menos 2 arquivos)")
        