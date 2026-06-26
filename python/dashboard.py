"""
============================================================
 Dashboard de Monitoramento de Vibração — ISO 20816
============================================================

 DEPENDÊNCIAS:
   pip install pyqtgraph PyQt6 numpy scipy h5py
============================================================
"""

import socket
import struct
import sys
import threading
import time
import queue
import collections
import csv
import os
from datetime import datetime

import numpy as np
from scipy.signal import butter, sosfiltfilt, detrend

import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtWidgets
import h5py

# ============================================================
# =================== CONFIGURAÇÃO ===========================
# ============================================================
UDP_PORT                  = int(os.environ.get("VIBRACAO_UDP_PORT", 5010))
SAMPLE_RATE_HZ            = 3200
FFT_WINDOW_SIZE           = 4096          
DISPLAY_BUFFER_SECONDS    = 10
DISPLAY_BUFFER_SIZE       = SAMPLE_RATE_HZ * DISPLAY_BUFFER_SECONDS
EXPORT_BUFFER_SECONDS     = 30
EXPORT_BUFFER_SIZE        = SAMPLE_RATE_HZ * EXPORT_BUFFER_SECONDS

LSB_PER_G                 = 256.0
GRAVITY_MS2               = 9.80665

FILTER_LOWCUT_HZ          = 10.0
FILTER_HIGHCUT_HZ         = 1500.0        

UI_UPDATE_FPS             = 60
FFT_UPDATE_FPS            = 15
DISPLAY_SAMPLES           = 1000

BYTES_PER_SAMPLE          = 14
HDF5_EXPORT_INTERVAL_S    = 30
HDF5_OUTPUT_DIR           = os.environ.get(
    "DADOS_VIBRACAO_DIR",
    os.path.join(os.path.expanduser("~"), "Downloads", "dados_vibracao"),
)
os.makedirs(HDF5_OUTPUT_DIR, exist_ok=True)

NOISE_FLOOR_FACTOR        = 1.5           
ISO_HISTORY_LENGTH        = 60

is_running = True

SAMPLE_DTYPE = np.dtype([
    ("sample_id",    "<u4"),
    ("timestamp_us", "<u4"),
    ("ax",           "<i2"),
    ("ay",           "<i2"),
    ("az",           "<i2"),
])
assert SAMPLE_DTYPE.itemsize == BYTES_PER_SAMPLE

STATUS_MAGIC = 0x53544154  
STATUS_DTYPE = np.dtype([
    ("magic",               "<u4"),
    ("jitter_last_us",      "<i4"),
    ("jitter_max_us",       "<u4"),
    ("service_interval_us", "<u4"),
    ("drop_count",          "<u4"),
    ("fifo_sat_count",      "<u4"),
    ("isr_count",           "<u4"),
    ("sample_counter",      "<u4"),
])
firmware_status = {}        

# ============================================================
# =================== ISO 20816 ==============================
# ============================================================
# A<2.3  |  B<4.5  |  C<7.1  |  D>=7.1  (mm/s RMS)
ISO_ZONE_LIMITS = (2.3, 4.5, 7.1)
ISO_ZONE_DEFINITIONS = [
    (ISO_ZONE_LIMITS[0], "Zona A — Excelente", "#00c853"),
    (ISO_ZONE_LIMITS[1], "Zona B — Aceitável", "#ffd600"),
    (ISO_ZONE_LIMITS[2], "Zona C — Alerta",    "#ff6d00"),
    (float("inf"),       "Zona D — Crítico",   "#d50000"),
]

def classify_iso_zone(velocity_rms_mms: float) -> tuple[str, str]:
    for upper_limit, zone_label, zone_color in ISO_ZONE_DEFINITIONS:
        if velocity_rms_mms < upper_limit:
            return zone_label, zone_color
    return ISO_ZONE_DEFINITIONS[-1][1], ISO_ZONE_DEFINITIONS[-1][2]

# ============================================================
# ================ Buffers circulares ========================
# ============================================================
display_buffers = {
    "ax": np.zeros(DISPLAY_BUFFER_SIZE, dtype=np.float32),
    "ay": np.zeros(DISPLAY_BUFFER_SIZE, dtype=np.float32),
    "az": np.zeros(DISPLAY_BUFFER_SIZE, dtype=np.float32),
}
display_timestamps  = np.zeros(DISPLAY_BUFFER_SIZE, dtype=np.uint64)
display_write_index = 0
display_buffer_lock = threading.Lock()

export_buffers = {
    "ax": np.zeros(EXPORT_BUFFER_SIZE, dtype=np.float32),
    "ay": np.zeros(EXPORT_BUFFER_SIZE, dtype=np.float32),
    "az": np.zeros(EXPORT_BUFFER_SIZE, dtype=np.float32),
}
export_timestamps  = np.zeros(EXPORT_BUFFER_SIZE, dtype=np.uint64)
export_write_index = 0
export_buffer_lock = threading.Lock()

def write_ring(buf: np.ndarray, data: np.ndarray, start: int) -> None:
    size, n = len(buf), len(data)
    end = start + n
    if end <= size:
        buf[start:end] = data
    else:
        k = size - start
        buf[start:] = data[:k]
        buf[:n - k] = data[k:]

# ============================================================
# ==================== Filtro ================================
# ============================================================
nyquist_frequency = 0.5 * SAMPLE_RATE_HZ
bandpass_sos = butter(
    4,
    [FILTER_LOWCUT_HZ / nyquist_frequency, FILTER_HIGHCUT_HZ / nyquist_frequency],
    btype="band",
    output="sos",
)
fft_frequencies     = np.fft.rfftfreq(FFT_WINDOW_SIZE, 1 / SAMPLE_RATE_HZ)
frequency_band_mask = (fft_frequencies >= FILTER_LOWCUT_HZ) & (fft_frequencies <= FILTER_HIGHCUT_HZ)
frequency_band      = fft_frequencies[frequency_band_mask]
hanning_window      = np.hanning(FFT_WINDOW_SIZE)
amplitude_scale     = np.sqrt(2) / np.sum(hanning_window)

# ============================================================
# =============== Núcleo da medição ISO ======================
# ============================================================
def velocity_rms_iso(accel_ms2: np.ndarray) -> float:
    n = len(accel_ms2)
    a = accel_ms2 - np.mean(accel_ms2)
    freqs = np.fft.rfftfreq(n, 1.0 / SAMPLE_RATE_HZ)
    spectrum = np.fft.rfft(a)

    velocity = np.zeros_like(spectrum)
    band = (freqs >= FILTER_LOWCUT_HZ) & (freqs <= FILTER_HIGHCUT_HZ)
    velocity[band] = spectrum[band] / (1j * 2.0 * np.pi * freqs[band])

    v = np.fft.irfft(velocity, n)
    return float(np.sqrt(np.mean(v * v)) * 1000.0)

def velocity_spectrum_display(accel_ms2: np.ndarray):
    signal = detrend(accel_ms2, type="constant")
    signal = sosfiltfilt(bandpass_sos, signal)
    windowed = signal * hanning_window
    accel_spectrum = np.abs(np.fft.rfft(windowed)) * amplitude_scale

    velocity_spectrum = np.zeros_like(accel_spectrum)
    nz = fft_frequencies > 1e-6
    velocity_spectrum[nz] = accel_spectrum[nz] / (2.0 * np.pi * fft_frequencies[nz])
    velocity_spectrum *= 1000.0

    band = velocity_spectrum[frequency_band_mask]
    noise_floor = float(np.median(band)) * NOISE_FLOOR_FACTOR
    clean = np.where(band > noise_floor, band, 0.0)

    if np.any(clean > 0):
        dominant_frequency = float(frequency_band[int(np.argmax(clean))])
    else:
        dominant_frequency = 0.0
    return clean, dominant_frequency

# ============================================================
# ================= Resultados FFT ===========================
# ============================================================
latest_fft_result = None
fft_result_lock   = threading.Lock()

velocity_rms_history = {
    axis: collections.deque(maxlen=ISO_HISTORY_LENGTH) for axis in display_buffers
}

fft_input_queue = queue.Queue(maxsize=2)

def fft_worker():
    global latest_fft_result
    while is_running:
        try:
            axis_data = fft_input_queue.get(timeout=1.0)
        except queue.Empty:
            continue

        computed = {}
        for axis, data in axis_data.items():
            data = data.astype(np.float64, copy=False)
            rms = velocity_rms_iso(data)                     
            spectrum, dominant = velocity_spectrum_display(data)  
            computed[axis] = {
                "spectrum": spectrum,
                "velocity_rms": rms,
                "dominant_freq": dominant,
            }

        with fft_result_lock:
            for axis, r in computed.items():
                velocity_rms_history[axis].append(r["velocity_rms"])
            latest_fft_result = computed

# ============================================================
# ============ Reconstrução do timestamp (wrap) ==============
# ============================================================
_ts_offset   = 0
_ts_last_raw = None

def to_monotonic_us(block_u32: np.ndarray) -> np.ndarray:
    global _ts_offset, _ts_last_raw
    out = np.empty(len(block_u32), dtype=np.uint64)
    for i, raw in enumerate(block_u32):
        raw = int(raw)
        if _ts_last_raw is not None and raw + (1 << 31) < _ts_last_raw:
            _ts_offset += (1 << 32)        
        out[i] = np.uint64(_ts_offset + raw)
        _ts_last_raw = raw
    return out

# ============================================================
# ================== UDP Listener / Processor ================
# ============================================================
udp_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
udp_socket.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 16 * 1024 * 1024)
udp_socket.bind(("0.0.0.0", UDP_PORT))
udp_socket.settimeout(1.0)
print(f"[UDP] SO_RCVBUF: {udp_socket.getsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF)/1024:.0f} KB")

udp_reception_stats = {
    "packets_received": 0,
    "samples_received": 0,
    "samples_lost":     0,
    "last_sample_id":   None,
}

raw_packet_queue: queue.Queue = queue.Queue(maxsize=2000)

def udp_listener():
    while is_running:
        try:
            raw_data, _ = udp_socket.recvfrom(4096)
            udp_reception_stats["packets_received"] += 1
            try:
                raw_packet_queue.put_nowait(raw_data)
            except queue.Full:
                try:
                    raw_packet_queue.get_nowait()
                except queue.Empty:
                    pass
                raw_packet_queue.put_nowait(raw_data)
        except socket.timeout:
            continue
        except OSError:
            break

def udp_processor():
    global display_write_index, export_write_index
    while is_running:
        try:
            raw = raw_packet_queue.get(timeout=1.0)
        except queue.Empty:
            continue

        if len(raw) == STATUS_DTYPE.itemsize:
            st = np.frombuffer(raw, dtype=STATUS_DTYPE)[0]
            if int(st["magic"]) == STATUS_MAGIC:
                firmware_status.update({
                    "jitter_last":      int(st["jitter_last_us"]),
                    "jitter_max":       int(st["jitter_max_us"]),
                    "service_interval": int(st["service_interval_us"]),
                    "drop":             int(st["drop_count"]),
                    "fifo_sat":         int(st["fifo_sat_count"]),
                    "isr":              int(st["isr_count"]),
                    "samples_fw":       int(st["sample_counter"]),
                })
                continue

        if len(raw) % BYTES_PER_SAMPLE != 0 or len(raw) == 0:
            continue                                   

        recs = np.frombuffer(raw, dtype=SAMPLE_DTYPE)  
        n = len(recs)

        first_id = int(recs["sample_id"][0])
        last_id  = int(recs["sample_id"][-1])
        prev = udp_reception_stats["last_sample_id"]
        if prev is not None:
            gap = first_id - prev - 1
            if gap > 0:
                udp_reception_stats["samples_lost"] += gap
        udp_reception_stats["last_sample_id"]    = last_id
        udp_reception_stats["samples_received"] += n

        ax = recs["ax"].astype(np.float32) / LSB_PER_G * GRAVITY_MS2
        ay = recs["ay"].astype(np.float32) / LSB_PER_G * GRAVITY_MS2
        az = recs["az"].astype(np.float32) / LSB_PER_G * GRAVITY_MS2
        ts = to_monotonic_us(recs["timestamp_us"])

        with display_buffer_lock:
            i = display_write_index
            write_ring(display_buffers["ax"], ax, i)
            write_ring(display_buffers["ay"], ay, i)
            write_ring(display_buffers["az"], az, i)
            write_ring(display_timestamps,    ts, i)
            display_write_index = (i + n) % DISPLAY_BUFFER_SIZE

        with export_buffer_lock:
            i = export_write_index
            write_ring(export_buffers["ax"], ax, i)
            write_ring(export_buffers["ay"], ay, i)
            write_ring(export_buffers["az"], az, i)
            write_ring(export_timestamps,    ts, i)
            export_write_index = (i + n) % EXPORT_BUFFER_SIZE

# ============================================================
# ================== HDF5 Export Thread ======================
# ============================================================
def hdf5_export_worker():
    while is_running:
        for _ in range(HDF5_EXPORT_INTERVAL_S):
            if not is_running:
                return
            time.sleep(1.0)

        with export_buffer_lock:
            idx = export_write_index
            ordered = {
                axis: np.concatenate((export_buffers[axis][idx:], export_buffers[axis][:idx]))
                for axis in export_buffers
            }
            ordered_ts = np.concatenate((export_timestamps[idx:], export_timestamps[:idx]))

        fname = os.path.join(HDF5_OUTPUT_DIR, datetime.now().strftime("vib_%Y%m%d_%H%M%S.h5"))
        try:
            with h5py.File(fname, "w") as f:
                g = f.create_group("vibration")
                for axis, data in ordered.items():
                    g.create_dataset(axis, data=data, compression="gzip")
                g.create_dataset("timestamps_us", data=ordered_ts, compression="gzip")
                g.attrs["sample_rate_hz"]        = SAMPLE_RATE_HZ
                g.attrs["export_buffer_seconds"] = EXPORT_BUFFER_SECONDS
                g.attrs["filter_band_hz"]        = (FILTER_LOWCUT_HZ, FILTER_HIGHCUT_HZ)
                g.attrs["iso_zone_limits_mms"]   = ISO_ZONE_LIMITS
                g.attrs["created_at"]            = datetime.now().isoformat()
        except Exception as export_error:
            print(f"[HDF5] Erro ao salvar: {export_error}")

# ============================================================
# ==================== Exportação CSV ========================
# ============================================================
def export_csv_snapshot():
    with display_buffer_lock:
        idx = display_write_index
        ordered = {
            axis: np.concatenate((display_buffers[axis][idx:],
                                  display_buffers[axis][:idx]))[-DISPLAY_SAMPLES:]
            for axis in display_buffers
        }
        ordered_ts = np.concatenate((display_timestamps[idx:],
                                     display_timestamps[:idx]))[-DISPLAY_SAMPLES:]

    fname = os.path.join(HDF5_OUTPUT_DIR, datetime.now().strftime("export_%Y%m%d_%H%M%S.csv"))
    with open(fname, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["timestamp_us", "ax_ms2", "ay_ms2", "az_ms2"])
        for k in range(len(ordered_ts)):
            w.writerow([int(ordered_ts[k]), ordered["ax"][k], ordered["ay"][k], ordered["az"][k]])
    print(f"[CSV] Exportado: {fname}")
    return fname

# ============================================================
# ========================= UI ================================
# ============================================================
qt_application = QtWidgets.QApplication(sys.argv)
pg.setConfigOptions(antialias=False, background="k")

main_window = QtWidgets.QWidget()
main_window.setWindowTitle("Monitoramento de Vibração ISO 20816")
main_window.resize(1800, 1000)
main_layout = QtWidgets.QVBoxLayout(main_window)
main_layout.setSpacing(4)

iso_header_label = QtWidgets.QLabel("Aguardando dados...")
iso_header_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
iso_header_label.setStyleSheet(
    "font-size:16px; font-weight:bold; color:#ffffff;"
    "background:#1a1a1a; padding:6px; border-radius:6px;"
)
main_layout.addWidget(iso_header_label)

udp_stats_label = QtWidgets.QLabel("UDP: aguardando...")
udp_stats_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
udp_stats_label.setStyleSheet("font-size:11px; color:#aaaaaa;")
main_layout.addWidget(udp_stats_label)

graphics_widget = pg.GraphicsLayoutWidget()
main_layout.addWidget(graphics_widget, stretch=1)

bottom_panel_layout = QtWidgets.QHBoxLayout()
data_health_label = QtWidgets.QLabel("Aquisição: aguardando...")
data_health_label.setStyleSheet("font-size:11px; color:#aaaaaa; padding:4px 12px;")
bottom_panel_layout.addWidget(data_health_label)

csv_export_button = QtWidgets.QPushButton("⬇ Exportar CSV")
csv_export_button.setStyleSheet(
    "background:#1565c0; color:white; font-size:12px; padding:6px 18px; border-radius:5px;"
)
csv_export_button.clicked.connect(lambda: export_csv_snapshot())
bottom_panel_layout.addWidget(csv_export_button)
main_layout.addLayout(bottom_panel_layout)

time_domain_curves  = {}
fft_spectrum_curves = {}
rms_history_curves  = {}
velocity_rms_labels = {}

AXIS_COLORS = {"ax": (255, 80, 80), "ay": (80, 255, 120), "az": (80, 200, 255)}
time_axis_seconds = np.linspace(-DISPLAY_SAMPLES / SAMPLE_RATE_HZ, 0, DISPLAY_SAMPLES)

for axis in ["ax", "ay", "az"]:
    p_time = graphics_widget.addPlot(title=f"{axis.upper()} — Tempo (m/s²)")
    p_time.setYRange(-20, 20)
    p_time.setLabel("bottom", "Tempo (s)")
    p_time.setLabel("left", "Aceleração (m/s²)")
    p_time.setDownsampling(mode="peak")
    p_time.setClipToView(True)
    time_domain_curves[axis] = p_time.plot(x=time_axis_seconds, pen=pg.mkPen(AXIS_COLORS[axis], width=1))

    p_fft = graphics_widget.addPlot(title=f"{axis.upper()} — Velocidade (mm/s RMS/bin)")
    p_fft.setXRange(0, 500)
    p_fft.setYRange(0, 20)
    p_fft.setLabel("bottom", "Frequência (Hz)")
    p_fft.setLabel("left", "Velocidade (mm/s)")
    p_fft.setDownsampling(mode="peak")
    fft_spectrum_curves[axis] = p_fft.plot(pen=pg.mkPen(AXIS_COLORS[axis], width=1))

    lbl = pg.LabelItem(justify="left")
    graphics_widget.addItem(lbl)
    velocity_rms_labels[axis] = lbl

    p_hist = graphics_widget.addPlot(title=f"{axis.upper()} — Histórico Vel RMS (mm/s)")
    p_hist.setYRange(0, max(10.0, ISO_ZONE_LIMITS[2] * 1.3))
    p_hist.setLabel("bottom", "Janelas FFT")
    p_hist.setLabel("left", "Vel RMS (mm/s)")

    p_hist.addLine(y=ISO_ZONE_LIMITS[0], pen=pg.mkPen("#00c853", style=QtCore.Qt.PenStyle.DashLine))
    p_hist.addLine(y=ISO_ZONE_LIMITS[1], pen=pg.mkPen("#ffd600", style=QtCore.Qt.PenStyle.DashLine))
    p_hist.addLine(y=ISO_ZONE_LIMITS[2], pen=pg.mkPen("#ff6d00", style=QtCore.Qt.PenStyle.DashLine))
    rms_history_curves[axis] = p_hist.plot(pen=pg.mkPen(AXIS_COLORS[axis], width=2))

    graphics_widget.nextRow()

# ============================================================
# =================== Update UI ==============================
# ============================================================
last_fft_submission_time = 0.0

def _read_window(start_offset):
    with display_buffer_lock:
        cur = display_write_index
        start = (cur - start_offset) % DISPLAY_BUFFER_SIZE
        if start < cur:
            return {a: display_buffers[a][start:cur].copy() for a in display_buffers}
        return {
            a: np.concatenate((display_buffers[a][start:], display_buffers[a][:cur]))
            for a in display_buffers
        }

def update_ui():
    global last_fft_submission_time
    now = time.time()
    should_fft = (now - last_fft_submission_time) > (1.0 / FFT_UPDATE_FPS)

    time_data = _read_window(DISPLAY_SAMPLES)
    for axis in time_data:
        time_domain_curves[axis].setData(x=time_axis_seconds, y=time_data[axis])

    warmed_up = udp_reception_stats["samples_received"] >= FFT_WINDOW_SIZE

    if should_fft and warmed_up:
        last_fft_submission_time = now
        fft_data = _read_window(FFT_WINDOW_SIZE)
        if all(len(fft_data[a]) == FFT_WINDOW_SIZE for a in fft_data) and not fft_input_queue.full():
            fft_input_queue.put_nowait(fft_data)

    if not warmed_up:
        got = udp_reception_stats["samples_received"]
        iso_header_label.setText(
            f"Aquecendo… {got}/{FFT_WINDOW_SIZE} amostras "
            f"({100.0 * got / FFT_WINDOW_SIZE:.0f}%)"
        )
        iso_header_label.setStyleSheet(
            "font-size:16px; font-weight:bold; color:#aaaaaa;"
            "background:#1a1a1a; padding:6px; border-radius:6px;"
        )

    with fft_result_lock:
        result = latest_fft_result

    if result:
        worst_rms, worst_axis = 0.0, "ax"
        for axis, r in result.items():
            fft_spectrum_curves[axis].setData(x=frequency_band, y=r["spectrum"])
            hist = list(velocity_rms_history[axis])
            if hist:
                rms_history_curves[axis].setData(x=np.arange(len(hist)), y=hist)

            zone_label, zone_color = classify_iso_zone(r["velocity_rms"])
            velocity_rms_labels[axis].setText(
                f"<span style='color:{zone_color};font-size:11pt;'>"
                f"<b>Vel RMS: {r['velocity_rms']:.3f} mm/s</b><br>"
                f"Freq Dom: {r['dominant_freq']:.1f} Hz<br>{zone_label}</span>"
            )
            if r["velocity_rms"] > worst_rms:
                worst_rms, worst_axis = r["velocity_rms"], axis

        wl, wc = classify_iso_zone(worst_rms)
        iso_header_label.setText(
            f"ISO 20816 | Pior: {worst_axis.upper()} | {worst_rms:.3f} mm/s → {wl}"
        )
        iso_header_label.setStyleSheet(
            f"font-size:16px; font-weight:bold; color:{wc};"
            "background:#1a1a1a; padding:6px; border-radius:6px;"
        )

    s = udp_reception_stats
    total = s["samples_received"] + s["samples_lost"]
    loss = 100.0 * s["samples_lost"] / total if total > 0 else 0.0
    udp_stats_label.setText(
        f"UDP: {s['packets_received']} pkts | {s['samples_received']} amostras | "
        f"Perdidas: {s['samples_lost']} ({loss:.2f}%) | "
        f"Fila interna: {raw_packet_queue.qsize()} pkts | "
        f"Buffer UI: {DISPLAY_BUFFER_SECONDS}s | Exportação: {EXPORT_BUFFER_SECONDS}s"
    )

    fw = firmware_status
    if fw:
        jl, jm, si = fw["jitter_last"], fw["jitter_max"], fw["service_interval"]
        absj = abs(jl)
        jcolor = ("#00c853" if absj < 1000 else
                  "#ffd600" if absj < 2500 else
                  "#ff6d00" if absj < 4000 else "#d50000")
        data_health_label.setText(
            f"Jitter serviço: {jl:+d} µs (máx {jm} µs) | "
            f"intervalo {si} µs (nom ~5000) | "
            f"ISR {fw['isr']} | Drop {fw['drop']} | FifoSat {fw['fifo_sat']}"
        )
        data_health_label.setStyleSheet(
            f"font-size:11px; color:{jcolor}; padding:4px 12px;"
            f"font-weight:{'bold' if absj >= 4000 else 'normal'};"
        )
    else:
        data_health_label.setText("Jitter de serviço: aguardando status do firmware…")
        data_health_label.setStyleSheet("font-size:11px; color:#aaaaaa; padding:4px 12px;")

# ============================================================
# ===================== Threads ==============================
# ============================================================
threads = [
    threading.Thread(target=udp_listener,       daemon=True, name="UDP-recv"),
    threading.Thread(target=udp_processor,      daemon=True, name="UDP-proc"),
    threading.Thread(target=fft_worker,         daemon=True, name="FFT"),
    threading.Thread(target=hdf5_export_worker, daemon=True, name="HDF5"),
]
for t in threads:
    t.start()

ui_refresh_timer = QtCore.QTimer()
ui_refresh_timer.timeout.connect(update_ui)
ui_refresh_timer.start(int(1000 / UI_UPDATE_FPS))      

# ============================================================
# ====================== Execução ============================
# ============================================================
if __name__ == "__main__":
    main_window.show()
    try:
        exit_code = qt_application.exec()
    finally:
        is_running = False
        udp_socket.close()
        for t in threads:
            t.join(timeout=2)
    sys.exit(exit_code)
