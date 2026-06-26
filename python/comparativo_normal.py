"""
============================================================
 Comparativo de velocidades — análise de vibração
============================================================

 Dependências: pip install h5py numpy matplotlib
============================================================
"""

import sys
import h5py
import numpy as np
import matplotlib.pyplot as plt
import os

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# ============================================================
# =============== Arquivo de comparação HDF5 =================
# ============================================================
PASTA = os.path.join(
    os.environ.get(
        "DADOS_VIBRACAO_DIR",
        os.path.join(os.path.expanduser("~"), "Downloads", "dados_vibracao"),
    ),
    "comparativo normal",
)

ARQUIVOS = [
    ("Mínima", "vib_20260622_195918.h5"),   
    ("Média",  "vib_20260622_192125.h5"),   
    ("Máxima", "vib_20260622_194406.h5"),   
]

EIXO_ESPECTRO = "ax"
FREQ_REDE_HZ = 60.0

DEFAULT_BAND       = (10.0, 1500.0)
DEFAULT_ISO_LIMITS = (2.3, 4.5, 7.1)
DEFAULT_SR         = 3200

CORES = ["#3498db", "#2ecc71", "#e74c3c"]   # mínima, média, máxima

# ============================================================
# =============== Carregamento + medição =====================
# ============================================================
def carregar(caminho):
    with h5py.File(caminho, "r") as hf:
        g = hf["vibration"]
        dados = {a: g[a][:] for a in ("ax", "ay", "az")}
        sr = int(g.attrs.get("sample_rate_hz", DEFAULT_SR))
        band = g.attrs.get("filter_band_hz", DEFAULT_BAND)
        low, high = float(band[0]), float(band[1])
        iso = tuple(float(x) for x in g.attrs.get("iso_zone_limits_mms", DEFAULT_ISO_LIMITS))
    return dados, sr, low, high, iso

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
    w = np.hanning(n)
    amp = np.sqrt(2) / np.sum(w)
    a = (accel_ms2 - np.mean(accel_ms2)) * w
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    acc = np.abs(np.fft.rfft(a)) * amp
    vel = np.zeros_like(acc)
    nz = freqs > 1e-6
    vel[nz] = acc[nz] / (2.0 * np.pi * freqs[nz]) * 1000.0
    mask = (freqs >= low) & (freqs <= high)
    return freqs[mask], vel[mask]

def pico_rotacao(freqs, vel, fmin=12.0, fmax=40.0):

    faixa = (freqs >= fmin) & (freqs <= fmax)
    if not np.any(faixa):
        return 0.0, 0.0
    i = np.argmax(vel[faixa])
    return float(freqs[faixa][i]), float(vel[faixa][i])

# ============================================================
# =========== Processamento dos três arquivos ================
# ============================================================
resultados = []
for rotulo, nome in ARQUIVOS:
    caminho = os.path.join(PASTA, nome)
    if not os.path.exists(caminho):
        print(f"[ERRO] não encontrei: {caminho}")
        continue
    dados, sr, low, high, iso = carregar(caminho)
    f_esp, v_esp = espectro_velocidade(dados[EIXO_ESPECTRO], sr, low, high)
    f_rot, _ = pico_rotacao(f_esp, v_esp)
    rms = {a: velocity_rms_iso(dados[a], sr, low, high) for a in dados}
    resultados.append(dict(rotulo=rotulo, f=f_esp, v=v_esp, f_rot=f_rot,
                           rms=rms, iso=iso, sr=sr))
    print(f"{rotulo:8s} | rotação(1x) ≈ {f_rot:5.1f} Hz | "
          f"Vel RMS  AX={rms['ax']:.2f}  AY={rms['ay']:.2f}  AZ={rms['az']:.2f} mm/s")

if len(resultados) < 2:
    print("\nPreciso de pelo menos 2 arquivos válidos. Verifique os nomes em ARQUIVOS.")
    raise SystemExit

iso_lim = resultados[0]["iso"]
f_rede2 = 2.0 * FREQ_REDE_HZ

# ============================================================
# ======= Figura 1: sobreposição dos espectros ===============
# ============================================================
fig1, ax = plt.subplots(figsize=(13, 6), facecolor="#1a1a2e")
ax.set_facecolor("#0d1117")
for r, cor in zip(resultados, CORES):
    ax.plot(r["f"], r["v"], color=cor, linewidth=1.0,
            label=f"{r['rotulo']} (1x ≈ {r['f_rot']:.1f} Hz)")
    ax.axvline(r["f_rot"], color=cor, linewidth=0.8, linestyle=":", alpha=0.7)

ax.axvline(f_rede2, color="#ffffff", linewidth=1.0, linestyle="--", alpha=0.7)
ax.text(f_rede2 + 6, ax.get_ylim()[1] * 0.92,
        f"{f_rede2:.0f} Hz\n2× rede (fixo)", color="#ffffff", fontsize=9, va="top")
ax.annotate("rotação (1x) migra →", xy=(0.18, 0.80), xycoords="axes fraction",
            color="#dddddd", fontsize=9)

ax.set_xlim(0, 300)
ax.set_xlabel("Frequência (Hz)", color="#cccccc")
ax.set_ylabel(f"Velocidade {EIXO_ESPECTRO.upper()} (mm/s RMS/bin)", color="#cccccc")
ax.set_title("Espectros sobrepostos — pico de rotação migra, 120 Hz (rede) fica fixo",
             color="white", fontsize=12)
ax.tick_params(colors="#aaaaaa")
for s in ax.spines.values():
    s.set_edgecolor("#333333")
ax.legend(facecolor="#1a1a2e", edgecolor="#333333", labelcolor="white", fontsize=9)
fig1.tight_layout()
fig1.savefig(os.path.join(PASTA, "comparativo_espectros.png"), dpi=150,
             facecolor=fig1.get_facecolor())

# ============================================================
# ========== Figura 2: Vel RMS × velocidade ==================
# ============================================================
fig2, ax2 = plt.subplots(figsize=(11, 6), facecolor="#1a1a2e")
ax2.set_facecolor("#0d1117")
rotulos = [r["rotulo"] for r in resultados]
x = np.arange(len(resultados))
for eixo, cor in zip(("ax", "ay", "az"), ("#e74c3c", "#2ecc71", "#3498db")):
    y = [r["rms"][eixo] for r in resultados]
    ax2.plot(x, y, "o-", color=cor, linewidth=1.8, markersize=7, label=eixo.upper())

a, b, c = iso_lim
ax2.axhline(a, color="#2ecc71", linestyle="--", linewidth=0.8, alpha=0.6)
ax2.axhline(b, color="#f1c40f", linestyle="--", linewidth=0.8, alpha=0.6)
ax2.axhline(c, color="#e67e22", linestyle="--", linewidth=0.8, alpha=0.6)
ax2.text(len(resultados) - 0.45, c, "  Zona C/D", color="#e67e22", fontsize=8, va="bottom")

ax2.set_xticks(x)
ax2.set_xticklabels(rotulos)
ax2.set_xlabel("Velocidade do ventilador", color="#cccccc")
ax2.set_ylabel("Vel RMS (mm/s)", color="#cccccc")
ax2.set_title("Vibração × velocidade — RMS cresce com a rotação", color="white", fontsize=12)
ax2.tick_params(colors="#aaaaaa")
for s in ax2.spines.values():
    s.set_edgecolor("#333333")
ax2.legend(facecolor="#1a1a2e", edgecolor="#333333", labelcolor="white", fontsize=9)
fig2.tight_layout()
fig2.savefig(os.path.join(PASTA, "comparativo_rms.png"), dpi=150,
             facecolor=fig2.get_facecolor())

print(f"\n[OK] Figuras salvas em {PASTA}:")
print("  - comparativo_espectros.png")
print("  - comparativo_rms.png")
plt.show()
