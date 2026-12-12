"""Módulo de auditoría histórica, exportación CSV/Excel (openpyxl) y figuras 2x2.

Provee funciones reutilizables para el Nodo 3 (Streamlit):
- Consolidación tabular con pandas.DatetimeIndex, filtros booleanos y groupby.
- Exportación a CSV y a libro Excel multi-hoja (.xlsx) con tres pestañas:
  1. Telemetria_Ambiental
  2. Calidad_Energia_FFT
  3. Bitacora_Disparos
- Generación del panel comparativo 2x2 (onda/FFT cruda vs. filtrada) en PNG.
"""

from __future__ import annotations

import io
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill

matplotlib.use("Agg")  # Backend sin ventana gráfica (seguro para Streamlit/CLI)
import matplotlib.pyplot as plt  # noqa: E402

RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
DIR_DATOS = RAIZ_PROYECTO / "datos"
DIR_FIGURAS = RAIZ_PROYECTO / "figuras"


def construir_dataframes_historicos(
    hist_ambiental: list[dict[str, Any]],
    hist_energia: list[dict[str, Any]],
    hist_disparos: list[dict[str, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Convierte las listas de eventos en DataFrames indexados cronológicamente."""
    def _a_df(registros: list[dict[str, Any]], columnas_defecto: list[str]) -> pd.DataFrame:
        if not registros:
            df_vacio = pd.DataFrame(columns=columnas_defecto)
            df_vacio.index = pd.DatetimeIndex([], name="timestamp")
            return df_vacio

        df = pd.DataFrame(registros)
        if "ts" in df.columns:
            df["timestamp"] = pd.to_datetime(df["ts"], unit="s", utc=True).dt.tz_convert(
                "America/Santiago"
            )
            df = df.set_index("timestamp").sort_index()
        return df

    df_amb = _a_df(
        hist_ambiental,
        ["ts", "temp_cruda_c", "temp_filtrada_c", "caudal_lpm", "pulsos"],
    )
    df_ene = _a_df(
        hist_energia,
        ["ts", "vrms_v", "vrms_fft_v", "thd_pct", "v1_50hz", "v3_150hz", "v5_250hz", "descartadas"],
    )
    df_disp = _a_df(
        hist_disparos,
        ["ts", "comando", "motivo", "thd_max", "v_nom", "temp_max"],
    )

    return df_amb, df_ene, df_disp


def resumir_auditoria_pandas(
    df_energia: pd.DataFrame,
    thd_limite: float = 8.0,
    v_min: float = 198.0,
    v_max: float = 242.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aplica filtrado booleano y agregación .groupby() por estado operativo.

    Retorna:
        (df_fuera_norma, df_resumen_groupby)
    """
    if df_energia.empty:
        return pd.DataFrame(), pd.DataFrame()

    df = df_energia.copy()

    # Filtro booleano compuesto (usando | y paréntesis obligatorios en Pandas)
    mascara_falla = (
        (df["thd_pct"] > thd_limite)
        | (df["vrms_v"] < v_min)
        | (df["vrms_v"] > v_max)
    )
    df["estado_operacion"] = np.where(mascara_falla, "FUERA_DE_NORMA", "NORMAL")

    df_fuera_norma = df[mascara_falla].copy()
    df_resumen = (
        df.groupby("estado_operacion")[["vrms_v", "thd_pct"]]
        .agg(["count", "mean", "max", "std"])
        .round(2)
    )
    return df_fuera_norma, df_resumen


def _preparar_para_excel(df: pd.DataFrame) -> pd.DataFrame:
    """Quita zona horaria del índice para compatibilidad estricta con openpyxl."""
    if df.empty:
        return df.copy()
    out = df.copy()
    if isinstance(out.index, pd.DatetimeIndex) and out.index.tz is not None:
        out.index = out.index.tz_localize(None)
    return out.reset_index()


def _formatear_hoja_openpyxl(ws: Any) -> None:
    """Aplica estilo profesional al encabezado y ajusta anchos de columna."""
    fill_header = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    font_header = Font(color="FFFFFF", bold=True)

    for cell in ws[1]:
        cell.fill = fill_header
        cell.font = font_header
        cell.alignment = Alignment(horizontal="center", vertical="center")

    for col in ws.columns:
        max_len = 0
        col_letter = col[0].column_letter
        for cell in col:
            val = "" if cell.value is None else str(cell.value)
            max_len = max(max_len, len(val))
        ws.column_dimensions[col_letter].width = min(max_len + 4, 42)


def exportar_excel_multihoja(
    df_ambiental: pd.DataFrame,
    df_energia: pd.DataFrame,
    df_disparos: pd.DataFrame,
    ruta_salida: Path | None = None,
) -> tuple[bytes, Path | None]:
    """Genera un libro Excel (.xlsx) multi-hoja con openpyxl.

    Pestañas obligatorias:
        1. Telemetria_Ambiental
        2. Calidad_Energia_FFT
        3. Bitacora_Disparos
    """
    buffer = io.BytesIO()
    hojas = {
        "Telemetria_Ambiental": _preparar_para_excel(df_ambiental),
        "Calidad_Energia_FFT": _preparar_para_excel(df_energia),
        "Bitacora_Disparos": _preparar_para_excel(df_disparos),
    }

    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        for nombre_hoja, df_hoja in hojas.items():
            df_hoja.to_excel(writer, sheet_name=nombre_hoja, index=False)
            _formatear_hoja_openpyxl(writer.sheets[nombre_hoja])

    contenido_bytes = buffer.getvalue()

    ruta_guardada: Path | None = None
    if ruta_salida is not None:
        ruta_salida.parent.mkdir(parents=True, exist_ok=True)
        ruta_salida.write_bytes(contenido_bytes)
        ruta_guardada = ruta_salida

    return contenido_bytes, ruta_guardada


def exportar_csv(df: pd.DataFrame, nombre_archivo: str) -> tuple[bytes, Path]:
    """Exporta un DataFrame a CSV en datos/ y retorna sus bytes UTF-8."""
    DIR_DATOS.mkdir(parents=True, exist_ok=True)
    ruta = DIR_DATOS / nombre_archivo
    df_limpio = _preparar_para_excel(df)
    csv_texto = df_limpio.to_csv(index=False)
    ruta.write_text(csv_texto, encoding="utf-8")
    return csv_texto.encode("utf-8"), ruta


def generar_panel_comparativo(
    t_ms: np.ndarray,
    v_cruda: np.ndarray,
    v_filtrada: np.ndarray,
    fs: float = 1000.0,
    thd_pct: float | None = None,
    vrms_v: float | None = None,
    ruta_salida: Path | None = None,
) -> tuple[bytes, Path | None]:
    """Genera el panel técnico 2x2 (tiempo y FFT: cruda vs. filtrada) en PNG."""
    t_arr = np.asarray(t_ms, dtype=float)
    vc = np.asarray(v_cruda, dtype=float)
    vf = np.asarray(v_filtrada, dtype=float)
    n = len(vc)

    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    mag_cruda = 2.0 * np.abs(np.fft.rfft(vc - np.mean(vc))) / n
    mag_filt = 2.0 * np.abs(np.fft.rfft(vf - np.mean(vf))) / n
    mag_cruda[0] /= 2.0
    mag_filt[0] /= 2.0

    fig, axes = plt.subplots(2, 2, figsize=(12, 7), dpi=130)
    titulo = "Panel Comparativo DSP — Onda Eléctrica Cruda vs. Fundamental Filtrada (filtfilt)"
    if vrms_v is not None and thd_pct is not None:
        titulo += f"\nVrms fundamental = {vrms_v:.2f} V | THD = {thd_pct:.2f} %"
    fig.suptitle(titulo, fontsize=11, fontweight="bold")

    # (0, 0) Tiempo crudo
    axes[0, 0].plot(t_arr, vc, color="#C0392B", linewidth=1.2)
    axes[0, 0].set_title("Dominio Temporal — Señal Cruda")
    axes[0, 0].set_xlabel("Tiempo [ms]")
    axes[0, 0].set_ylabel("Tensión [V]")
    axes[0, 0].grid(True, linestyle="--", alpha=0.4)

    # (0, 1) FFT cruda
    axes[0, 1].stem(freqs, mag_cruda, linefmt="#C0392B", markerfmt="ro", basefmt=" ")
    axes[0, 1].set_title("Espectro FFT — Señal Cruda (50, 150, 250 Hz)")
    axes[0, 1].set_xlabel("Frecuencia [Hz]")
    axes[0, 1].set_ylabel("Amplitud pico [V]")
    axes[0, 1].set_xlim(0, 500)
    axes[0, 1].grid(True, linestyle="--", alpha=0.4)

    # (1, 0) Tiempo filtrado
    axes[1, 0].plot(t_arr, vf, color="#1F618D", linewidth=1.4)
    axes[1, 0].set_title("Dominio Temporal — Fundamental Filtrada (45–55 Hz, fase cero)")
    axes[1, 0].set_xlabel("Tiempo [ms]")
    axes[1, 0].set_ylabel("Tensión [V]")
    axes[1, 0].grid(True, linestyle="--", alpha=0.4)

    # (1, 1) FFT filtrada
    axes[1, 1].stem(freqs, mag_filt, linefmt="#1F618D", markerfmt="bo", basefmt=" ")
    axes[1, 1].set_title("Espectro FFT — Fundamental Filtrada")
    axes[1, 1].set_xlabel("Frecuencia [Hz]")
    axes[1, 1].set_ylabel("Amplitud pico [V]")
    axes[1, 1].set_xlim(0, 500)
    axes[1, 1].grid(True, linestyle="--", alpha=0.4)

    fig.tight_layout(rect=(0, 0, 1, 0.94))

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    png_bytes = buf.getvalue()

    ruta_guardada: Path | None = None
    if ruta_salida is not None:
        ruta_salida.parent.mkdir(parents=True, exist_ok=True)
        ruta_salida.write_bytes(png_bytes)
        ruta_guardada = ruta_salida

    return png_bytes, ruta_guardada


if __name__ == "__main__":
    print("=== Prueba Unitaria de libs/reportes.py ===")
    ahora = datetime.now().timestamp()

    amb_demo = [
        {"ts": ahora + i, "temp_cruda_c": 28.0 + i * 0.2, "temp_filtrada_c": 28.0 + i * 0.15, "caudal_lpm": 12.0, "pulsos": 18}
        for i in range(6)
    ]
    ene_demo = [
        {"ts": ahora + i, "vrms_v": 220.0, "vrms_fft_v": 220.1, "thd_pct": 4.8 if i < 3 else 10.2, "v1_50hz": 311.0, "v3_150hz": 12.0 if i < 3 else 28.0, "v5_250hz": 6.0, "descartadas": 0}
        for i in range(6)
    ]
    disp_demo = [
        {"ts": ahora + 3, "comando": "TRIP", "motivo": "THD alto (10.20% > 8.0%)", "thd_max": 8.0, "v_nom": 220.0, "temp_max": 60.0}
    ]

    df_a, df_e, df_d = construir_dataframes_historicos(amb_demo, ene_demo, disp_demo)
    df_fallas, df_res = resumir_auditoria_pandas(df_e)
    print(f"Eventos fuera de norma: {len(df_fallas)}")
    print("Resumen groupby():\n", df_res)

    _, ruta_xlsx = exportar_excel_multihoja(
        df_a, df_e, df_d, ruta_salida=DIR_DATOS / "prueba_auditoria.xlsx"
    )
    print(f"Excel multi-hoja generado en: {ruta_xlsx}")

    t_demo = np.arange(200, dtype=float)
    v_f = 311.0 * np.sin(2 * np.pi * 50.0 * t_demo / 1000.0)
    v_c = v_f + 28.0 * np.sin(2 * np.pi * 150.0 * t_demo / 1000.0) + 14.0 * np.sin(2 * np.pi * 250.0 * t_demo / 1000.0)
    _, ruta_png = generar_panel_comparativo(
        t_demo, v_c, v_f, fs=1000.0, thd_pct=10.05, vrms_v=219.9,
        ruta_salida=DIR_FIGURAS / "prueba_panel_2x2.png",
    )
    print(f"Panel 2x2 PNG generado en   : {ruta_png}")