"""
============================================================
 Comparativo EQUILIBRADO vs DESBALANCEADO — análise de vibração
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
PASTA = os.environ.get(
    "DADOS_VIBRACAO_DIR",
    os.path.join(os.path.expanduser("~"), "Downloads", "dados_vibracao"),
)

# Para cada velocidade: (arquivo_equilibrado, arquivo_desbalanceado)
CAPTURAS = {
    "Mínima": ("vib_20260622_195918.h5", "vib_20260622_210908.h5"),   
    "Média":  ("vib_20260622_192055.h5", "vib_20260622_212948.h5")   
    #"Máxima": ("vib_equilibrado_max.h5", "vib_desbalanceado_max.h5"),   
}

ROT_FMIN, ROT_FMAX = 8.0, 35.0

FREQ_REDE_HZ = 60.0
DEFAULT_BAND       = (10.0, 1500.0)
DEFAULT_ISO_LIMITS = (2.3, 4.5, 7.1)
DEFAULT_SR         = 3200

COR_EQ  = "#2ecc71"   # equilibrado (verde)
COR_DES = "#e74c3c"   # desbalanceado (vermelho)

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

def pico_rotacao(freqs, vel, fmin=ROT_FMIN, fmax=ROT_FMAX):
    faixa = (freqs >= fmin) & (freqs <= fmax)
    if not np.any(faixa):
        return 0.0, 0.0
    i = np.argmax(vel[faixa])
    return float(freqs[faixa][i]), float(vel[faixa][i])

def zona_iso(rms, iso):
    a, b, c = iso
    if rms < a:  return "A — Excelente"
    if rms < b:  return "B — Aceitável"
    if rms < c:  return "C — Insatisf."
    return "D — Crítico"

def medir(caminho):
    dados, sr, low, high, iso = carregar(caminho)
    espectros = {a: espectro_velocidade(dados[a], sr, low, high) for a in dados}
    rms = {a: velocity_rms_iso(dados[a], sr, low, high) for a in dados}
    pior = max(rms, key=rms.get)
    f, v = espectros[pior]
    frot, vrot = pico_rotacao(f, v)
    return dict(f=f, v=v, frot=frot, vrot=vrot, rms=rms, espectros=espectros,
                pior=pior, rms_pior=rms[pior], iso=iso, sr=sr)

# ============================================================
# ============ Processamento das velocidades==================
# ============================================================
def existe(nome):
    return bool(nome) and os.path.exists(os.path.join(PASTA, nome))

processados = {} 
print("="*64)
for vel, (arq_eq, arq_des) in CAPTURAS.items():
    par = {}
    if existe(arq_eq):
        par["eq"] = medir(os.path.join(PASTA, arq_eq))
    if existe(arq_des):
        par["des"] = medir(os.path.join(PASTA, arq_des))
    if not par:
        print(f"[--] {vel}: nenhum arquivo encontrado (pulando)")
        continue
    processados[vel] = par

    def linha(tag, d):
        if d is None:
            print(f"   {tag:14s}: (sem arquivo)")
            return
        z = zona_iso(d["rms_pior"], d["iso"])
        print(f"   {tag:14s}: 1×≈{d['frot']:5.1f} Hz | pior {d['pior'].upper()}="
              f"{d['rms_pior']:6.2f} mm/s | Zona {z}")
    print(f"[{vel}]")
    linha("equilibrado",  par.get("eq"))
    linha("desbalanceado", par.get("des"))
    if "eq" in par and "des" in par:
        fator = par["des"]["rms_pior"] / max(par["eq"]["rms_pior"], 1e-9)
        print(f"   --> aumento do pior eixo: x{fator:.1f}")
print("="*64)

if not processados:
    print("\nNenhum arquivo válido. Preencha CAPTURAS com os nomes reais.")
    raise SystemExit

# ============================================================
# === Figura 1: espectros emparelhados por velocidade ========
# ============================================================
pares_completos = [(v, p) for v, p in processados.items() if "eq" in p and "des" in p]

if pares_completos:
    n = len(pares_completos)
    figA, axes = plt.subplots(n, 1, figsize=(13, 3.6 * n),
                              facecolor="#1a1a2e", squeeze=False)
    f_rede2 = 2.0 * FREQ_REDE_HZ
    for ax, (vel, p) in zip(axes[:, 0], pares_completos):
        ax.set_facecolor("#0d1117")
        eixo = p["des"]["pior"]   
        f_eq,  v_eq  = p["eq"]["espectros"][eixo]
        f_des, v_des = p["des"]["espectros"][eixo]
        ax.plot(f_eq,  v_eq,  color=COR_EQ,  linewidth=1.0,
                label=f"Equilibrado ({eixo.upper()}={p['eq']['rms'][eixo]:.1f})")
        ax.plot(f_des, v_des, color=COR_DES, linewidth=1.0, alpha=0.85,
                label=f"Desbalanceado ({eixo.upper()}={p['des']['rms'][eixo]:.1f})")
        ax.axvline(p["des"]["frot"], color=COR_DES, linestyle=":", linewidth=0.9, alpha=0.8)
        ax.axvline(f_rede2, color="#ffffff", linestyle="--", linewidth=0.9, alpha=0.6)
        ax.text(f_rede2 + 4, ax.get_ylim()[1]*0.85, "120 Hz\n(rede)",
                color="#cccccc", fontsize=8, va="top")
        ax.text(p["des"]["frot"] + 3, ax.get_ylim()[1]*0.92,
                f"1× ≈ {p['des']['frot']:.1f} Hz", color=COR_DES, fontsize=9)
        ax.set_xlim(0, 250)
        ax.set_ylabel(f"Vel {eixo.upper()} (mm/s/bin)", color="#cccccc")
        ax.set_title(f"{vel} — equilibrado × desbalanceado (massa 9 g)",
                     color="white", fontsize=11)
        ax.tick_params(colors="#aaaaaa")
        for s in ax.spines.values():
            s.set_edgecolor("#333333")
        ax.legend(facecolor="#1a1a2e", edgecolor="#333333", labelcolor="white", fontsize=8)
    axes[-1, 0].set_xlabel("Frequência (Hz)", color="#cccccc")
    figA.tight_layout()
    figA.savefig(os.path.join(PASTA, "desbal_espectros.png"), dpi=150,
                 facecolor=figA.get_facecolor())
    print("[OK] desbal_espectros.png")

# ============================================================
# === Figura 2: barras Vel RMS antes/depois por velocidade ===
# ============================================================
vels = list(processados.keys())
x = np.arange(len(vels))
larg = 0.38
eq_vals  = [processados[v]["eq"]["rms_pior"]  if "eq"  in processados[v] else 0 for v in vels]
des_vals = [processados[v]["des"]["rms_pior"] if "des" in processados[v] else 0 for v in vels]

figB, axB = plt.subplots(figsize=(11, 6), facecolor="#1a1a2e")
axB.set_facecolor("#0d1117")
axB.bar(x - larg/2, eq_vals,  larg, color=COR_EQ,  label="Equilibrado")
axB.bar(x + larg/2, des_vals, larg, color=COR_DES, label="Desbalanceado (9 g)")

iso_lim = next(iter(processados.values())).get("eq", next(iter(processados.values())).get("des"))["iso"]
a, b, c = iso_lim
for y, cor, txt in [(a, "#2ecc71", "A/B"), (b, "#f1c40f", "B/C"), (c, "#e67e22", "C/D")]:
    axB.axhline(y, color=cor, linestyle="--", linewidth=0.8, alpha=0.6)
    axB.text(len(vels)-0.4, y, f"  {txt}", color=cor, fontsize=8, va="bottom")

for xi, (e, d) in enumerate(zip(eq_vals, des_vals)):
    if e > 0: axB.text(xi - larg/2, e, f"{e:.1f}", ha="center", va="bottom",
                       color="white", fontsize=8)
    if d > 0: axB.text(xi + larg/2, d, f"{d:.1f}", ha="center", va="bottom",
                       color="white", fontsize=8)

axB.set_xticks(x); axB.set_xticklabels(vels)
axB.set_xlabel("Velocidade do ventilador", color="#cccccc")
axB.set_ylabel("Vel RMS — pior eixo (mm/s)", color="#cccccc")
axB.set_title("Impacto do desbalanceamento na Vel RMS (por velocidade)",
              color="white", fontsize=12)
axB.tick_params(colors="#aaaaaa")
for s in axB.spines.values():
    s.set_edgecolor("#333333")
axB.legend(facecolor="#1a1a2e", edgecolor="#333333", labelcolor="white", fontsize=9)
figB.tight_layout()
figB.savefig(os.path.join(PASTA, "desbal_rms.png"), dpi=150,
             facecolor=figB.get_facecolor())
print("[OK] desbal_rms.png")
print(f"\nFiguras salvas em {PASTA}")
plt.show()
