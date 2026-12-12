"""Curación cronológica (Pandas) y motor DSP (NumPy + SciPy).

Convierte ventanas de tramas crudas a unidades físicas, reconstruye huecos
aislados mediante DatetimeIndex e interpolación lineal, calcula el espectro
real (rfft) y la Distorsión Armónica Total (THD), y aplica filtrado digital
Butterworth bidireccional sin desfase (filtfilt).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import signal

from acondicionamiento import (
    adc_a_temperatura_lm35,
    adc_a_voltaje_red,
    pulsos_a_caudal_lpm,
)

FS_NOMINAL_HZ: float = 1000.0
N_VENTANA_DEFECTO: int = 200  # 200 ms a 1000 Hz -> resolución espectral df = 5 Hz


def curar_ventana_pandas(
    registros: list[dict[str, int]],
    fs: float = FS_NOMINAL_HZ,
    t0_epoch_s: float | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """Convierte registros crudos a unidades físicas y cura huecos temporales.

    Separa el flujo rápido (onda eléctrica AC) del flujo lento (temperatura y
    caudal), indexa cronológicamente con DatetimeIndex y aplica interpolación
    lineal + bfill/ffill para preservar equidistancia temporal y cero nulos.

    Retorna:
        (df_rapido, df_lento, resumen_curacion)
    """
    if not registros:
        raise ValueError("La lista de registros está vacía.")

    df = pd.DataFrame(registros)

    # Conversión vectorizada de cuentas ADC a unidades físicas reales
    df["v_ac"] = adc_a_voltaje_red(df["adc_ac"].to_numpy(dtype=float))
    df["temp_c"] = adc_a_temperatura_lm35(df["adc_temp"].to_numpy(dtype=float))

    # Reconstrucción de rejilla temporal uniforme de 1 ms usando t_ms del MCU
    dt_ms = int(round(1000.0 / fs))
    t_inicio = int(df["t_ms"].iloc[0])
    t_fin = int(df["t_ms"].iloc[-1])

    # Eliminar duplicados de t_ms si los hubiera antes de reindexar
    df = df.drop_duplicates(subset=["t_ms"], keep="last").set_index("t_ms")

    rejilla_ms = np.arange(t_inicio, t_fin + dt_ms, dt_ms, dtype=int)
    df_re = df.reindex(rejilla_ms)
    nulos_antes = int(df_re["v_ac"].isna().sum())

    # Índice cronológico DatetimeIndex
    if t0_epoch_s is None:
        base_ts = pd.Timestamp.now(tz="UTC") - pd.to_timedelta(
            t_fin - t_inicio, unit="ms"
        )
    else:
        base_ts = pd.Timestamp(t0_epoch_s, unit="s", tz="UTC")

    dt_index = base_ts + pd.to_timedelta(df_re.index - t_inicio, unit="ms")
    df_re.index = dt_index
    df_re.index.name = "timestamp"

    # Curación: interpolación lineal + bfill/ffill en bordes -> cero nulos
    df_re["v_ac"] = (
        df_re["v_ac"].interpolate(method="linear").bfill().ffill()
    )
    df_re["temp_c"] = (
        df_re["temp_c"].interpolate(method="linear").bfill().ffill()
    )
    df_re["pulsos"] = df_re["pulsos"].fillna(0.0)

    # Separación de flujo rápido (onda AC) y flujo lento (variables ambientales)
    df_rapido = df_re[["v_ac"]].copy()
    df_lento = df_re[["temp_c", "pulsos"]].copy()

    nulos_despues = int(
        df_rapido.isna().sum().sum() + df_lento.isna().sum().sum()
    )
    duracion_s = max(len(df_lento) / fs, 1.0 / fs)
    caudal_lpm = float(pulsos_a_caudal_lpm(df_lento["pulsos"].sum(), duracion_s))

    resumen = {
        "n_muestras_recibidas": float(len(registros)),
        "n_muestras_rejilla": float(len(df_rapido)),
        "nulos_interpolados": float(nulos_antes),
        "nulos_restantes": float(nulos_despues),
        "caudal_lpm": caudal_lpm,
    }
    return df_rapido, df_lento, resumen


def calcular_espectro_thd(
    v_ac: np.ndarray,
    fs: float = FS_NOMINAL_HZ,
    f_fund: float = 50.0,
    max_armonico: int = 9,
) -> dict[str, object]:
    """Calcula el espectro FFT real normalizado y la Distorsión Armónica Total.

    Sobre N = 200 muestras a fs = 1000 Hz, la resolución espectral es df = 5 Hz,
    cayendo exactamente sobre 50 Hz, 100 Hz, ..., 450 Hz sin fuga espectral.
    """
    senal = np.asarray(v_ac, dtype=float)
    n = len(senal)
    if n < 20:
        raise ValueError(f"Se requieren al menos 20 muestras para FFT, llegaron {n}.")

    # Restar componente DC residual antes de aplicar rfft
    senal_sin_dc = senal - np.mean(senal)

    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    mag = 2.0 * np.abs(np.fft.rfft(senal_sin_dc)) / n
    mag[0] /= 2.0
    if n % 2 == 0:
        mag[-1] /= 2.0

    def amplitud_en(freq_objetivo: float) -> float:
        idx = int(np.argmin(np.abs(freqs - freq_objetivo)))
        return float(mag[idx])

    v1_pico = amplitud_en(f_fund)
    armonicos: dict[int, float] = {}
    suma_cuadrados = 0.0

    for orden in range(2, max_armonico + 1):
        f_arm = orden * f_fund
        if f_arm >= fs / 2.0:
            break
        v_n = amplitud_en(f_arm)
        armonicos[orden] = v_n
        suma_cuadrados += v_n**2

    thd_pct = (
        (np.sqrt(suma_cuadrados) / v1_pico) * 100.0 if v1_pico > 1e-6 else 0.0
    )

    return {
        "freqs_hz": freqs,
        "magnitudes_v": mag,
        "v1_pico_v": v1_pico,
        "v1_rms_fft_v": v1_pico / np.sqrt(2.0),
        "armonicos_v": armonicos,
        "thd_pct": float(thd_pct),
    }


def filtrar_fundamental_ac(
    v_ac: np.ndarray,
    fs: float = FS_NOMINAL_HZ,
    f_low: float = 45.0,
    f_high: float = 55.0,
    orden: int = 2,
) -> tuple[np.ndarray, float]:
    """Aísla la componente fundamental (45–55 Hz) sin desfase usando filtfilt.

    Usa orden=2 (4.º orden pasa-banda, 8.º efectivo bidireccional) y el método
    de Gustafsson (method='gust') para evitar atenuación en los bordes de la
    ventana de 200 ms.
    """
    senal = np.asarray(v_ac, dtype=float)
    senal_sin_dc = senal - np.mean(senal)
    nyq = 0.5 * fs

    b, a = signal.butter(orden, [f_low / nyq, f_high / nyq], btype="bandpass")
    v_fund = signal.filtfilt(b, a, senal_sin_dc, method="gust")
    v_rms = float(np.sqrt(np.mean(v_fund**2)))
    return v_fund, v_rms


def filtrar_temperatura(
    temp_c: np.ndarray,
    fs: float = FS_NOMINAL_HZ,
    f_corte: float = 5.0,
    orden: int = 2,
) -> tuple[np.ndarray, float]:
    """Aplica filtro Butterworth pasa-bajos fase cero (filtfilt) a la temperatura."""
    serie = np.asarray(temp_c, dtype=float)
    nyq = 0.5 * fs
    if len(serie) <= 3 * (orden + 1):
        return serie.copy(), float(np.mean(serie))

    b, a = signal.butter(orden, f_corte / nyq, btype="lowpass")
    temp_filtrada = signal.filtfilt(b, a, serie)
    return temp_filtrada, float(np.mean(temp_filtrada))


def procesar_ventana_completa(
    registros: list[dict[str, int]],
    fs: float = FS_NOMINAL_HZ,
) -> dict[str, object]:
    """Ejecuta el pipeline completo de Fase 2 sobre una ventana de tramas."""
    df_rapido, df_lento, curacion = curar_ventana_pandas(registros, fs=fs)

    v_cruda = df_rapido["v_ac"].to_numpy(dtype=float)
    t_cruda = df_lento["temp_c"].to_numpy(dtype=float)

    espectro = calcular_espectro_thd(v_cruda, fs=fs)
    v_filtrada, vrms_fund = filtrar_fundamental_ac(v_cruda, fs=fs)
    _, temp_filtrada_c = filtrar_temperatura(t_cruda, fs=fs)

    return {
        "df_rapido": df_rapido,
        "df_lento": df_lento,
        "curacion": curacion,
        "v_cruda": v_cruda,
        "v_filtrada": v_filtrada,
        "vrms_v": vrms_fund,
        "vrms_fft_v": float(espectro["v1_rms_fft_v"]),
        "thd_pct": float(espectro["thd_pct"]),
        "freqs_hz": espectro["freqs_hz"],
        "magnitudes_v": espectro["magnitudes_v"],
        "armonicos_v": espectro["armonicos_v"],
        "temp_c": temp_filtrada_c,
        "caudal_lpm": float(curacion["caudal_lpm"]),
    }


if __name__ == "__main__":
    from acondicionamiento import temperatura_lm35_a_adc, voltaje_red_a_adc

    print("=== Validación Sintética de libs/dsp.py ===")
    fs_test = 1000.0
    n_test = 200  # 200 ms -> 10 ciclos de 50 Hz
    t = np.arange(n_test) / fs_test

    # Señal conocida: 220 Vrms (50 Hz) + 8 % en 150 Hz + 6 % en 250 Hz
    # THD teórico = sqrt(0.08^2 + 0.06^2) * 100 % = 10.00 %
    v1_pico = 220.0 * np.sqrt(2.0)
    v_sint = (
        v1_pico * np.sin(2.0 * np.pi * 50.0 * t)
        + 0.08 * v1_pico * np.sin(2.0 * np.pi * 150.0 * t)
        + 0.06 * v1_pico * np.sin(2.0 * np.pi * 250.0 * t)
    )
    cuentas_ac = voltaje_red_a_adc(v_sint)
    cuentas_temp = temperatura_lm35_a_adc(np.full(n_test, 32.5))

    # Simular 2 tramas perdidas (índices 50 y 120) para validar interpolación
    registros_prueba = [
        {
            "seq": i,
            "t_ms": i,
            "adc_ac": int(cuentas_ac[i]),
            "adc_temp": int(cuentas_temp[i]),
            "pulsos": 1 if i % 10 == 0 else 0,
        }
        for i in range(n_test)
        if i not in (50, 120)
    ]

    res = procesar_ventana_completa(registros_prueba, fs=fs_test)
    cur = res["curacion"]

    print(
        f"Curación Pandas  : recibidas={int(cur['n_muestras_recibidas'])}, "
        f"rejilla={int(cur['n_muestras_rejilla'])}, "
        f"interpolados={int(cur['nulos_interpolados'])}, "
        f"nulos_restantes={int(cur['nulos_restantes'])}"
    )
    print(f"Vrms (filtfilt)  : {res['vrms_v']:.2f} V (esperado ~220.00 V)")
    print(f"Vrms (FFT 50 Hz) : {res['vrms_fft_v']:.2f} V (esperado ~220.00 V)")
    print(f"THD calculado    : {res['thd_pct']:.2f} % (teórico: 10.00 %)")
    print(f"Temperatura filt.: {res['temp_c']:.2f} °C (esperado ~32.50 °C)")
    print(f"Caudal calculado : {res['caudal_lpm']:.2f} L/min (esperado 13.33 L/min)")