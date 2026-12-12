"""Nodo 3: HMI Supervisoria en Streamlit y Auditoría Histórica.

Se suscribe en segundo plano vía MQTT al comodín multinivel '<base>/#' para
visualizar en vivo las formas de onda, espectro FFT, variables ambientales y
estado de conexión (Last Will) de los nodos. Permite actualizar en caliente los
umbrales retenidos y exportar reportes auditables en CSV, Excel (.xlsx) y PNG.

Ejecución:
    streamlit run scripts/nodo3_hmi.py
"""

from __future__ import annotations

import collections
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import paho.mqtt.client as mqtt
import streamlit as st

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RUTA_LIBS = Path(__file__).resolve().parent.parent / "libs"
if str(RUTA_LIBS) not in sys.path:
    sys.path.append(str(RUTA_LIBS))

from mqtt_comun import (  # noqa: E402
    BASE_TOPICO_DEFECTO,
    BROKER_DEFECTO,
    PUERTO_MQTT_DEFECTO,
    SUB_CONTROL,
    SUB_UMBRALES,
    UMBRALES_DEFECTO,
    crear_cliente,
    decodificar_json,
    publicar_json,
    topico,
)
from reportes import (  # noqa: E402
    DIR_DATOS,
    DIR_FIGURAS,
    construir_dataframes_historicos,
    exportar_csv,
    exportar_excel_multihoja,
    generar_panel_comparativo,
    resumir_auditoria_pandas,
)


class EstadoHMI:
    """Almacén thread-safe para la telemetría en vivo e histórico del Nodo 3."""

    def __init__(self, broker: str, puerto: int, base: str) -> None:
        self.broker = broker
        self.puerto = puerto
        self.base = base.strip("/")
        self.lock = threading.Lock()

        # Estados de nodos reportados por Last Will (estado/<nodo>)
        self.estados_nodos: dict[str, str] = {
            "nodo1": "offline",
            "nodo2": "offline",
            "nodo3": "online",
        }

        # Últimos paquetes recibidos
        self.ultima_onda: dict[str, Any] | None = None
        self.ultimo_espectro: dict[str, Any] | None = None
        self.ultima_temp: dict[str, Any] | None = None
        self.ultimo_caudal: dict[str, Any] | None = None
        self.ultimo_control: dict[str, Any] = {
            "comando": "NORMAL",
            "motivo": "Sin disparos registrados",
            "ts": None,
        }
        self.umbrales_actuales: dict[str, float] = dict(UMBRALES_DEFECTO)

        # Buffers circulares para auditoría histórica
        self.hist_ambiental: collections.deque[dict[str, Any]] = collections.deque(maxlen=2000)
        self.hist_energia: collections.deque[dict[str, Any]] = collections.deque(maxlen=2000)
        self.hist_disparos: collections.deque[dict[str, Any]] = collections.deque(maxlen=500)

        self._temp_cache: dict[str, Any] = {}
        self._caudal_cache: dict[str, Any] = {}

        # Cliente MQTT en segundo plano suscrito al comodín multinivel '#'
        self.cliente = crear_cliente(
            nombre_nodo="nodo3",
            base=self.base,
            suscripciones=[(topico("#", base=self.base), 1)],
            on_message=self._on_message,
        )
        self.cliente.connect(self.broker, self.puerto, keepalive=30)
        self.cliente.loop_start()

    def _on_message(
        self, _client: mqtt.Client, _userdata: Any, msg: mqtt.MQTTMessage
    ) -> None:
        prefijo = f"{self.base}/"
        if not msg.topic.startswith(prefijo):
            return
        sub = msg.topic[len(prefijo) :]

        # 1. Mensajes de texto plano de Last Will: estado/<nodo>
        if sub.startswith("estado/"):
            nodo = sub.split("/", 1)[1]
            valor = msg.payload.decode("utf-8", errors="replace").strip().lower()
            with self.lock:
                self.estados_nodos[nodo] = valor
            return

        # 2. Mensajes JSON
        datos = decodificar_json(msg.payload)
        if datos is None:
            return

        with self.lock:
            if sub == "energia/onda":
                self.ultima_onda = datos

            elif sub == "energia/espectro":
                self.ultimo_espectro = datos
                arm = datos.get("armonicos_v", {})
                self.hist_energia.append(
                    {
                        "ts": datos.get("ts", time.time()),
                        "vrms_v": datos.get("vrms_v"),
                        "vrms_fft_v": datos.get("vrms_fft_v"),
                        "thd_pct": datos.get("thd_pct"),
                        "v1_50hz": round(float(datos.get("vrms_fft_v", 0.0)) * np.sqrt(2.0), 2),
                        "v3_150hz": arm.get("3", 0.0),
                        "v5_250hz": arm.get("5", 0.0),
                        "descartadas": datos.get("descartadas", 0),
                    }
                )

            elif sub == "ambiente/temp":
                self.ultima_temp = datos
                self._temp_cache = datos
                self._registrar_ambiental(datos.get("ts", time.time()))

            elif sub == "ambiente/caudal":
                self.ultimo_caudal = datos
                self._caudal_cache = datos

            elif sub == SUB_CONTROL:
                self.ultimo_control = datos
                umb = datos.get("umbrales", self.umbrales_actuales)
                self.hist_disparos.append(
                    {
                        "ts": datos.get("ts", time.time()),
                        "comando": datos.get("comando", ""),
                        "motivo": datos.get("motivo", ""),
                        "thd_max": umb.get("thd_max", self.umbrales_actuales["thd_max"]),
                        "v_nom": umb.get("v_nom", self.umbrales_actuales["v_nom"]),
                        "temp_max": umb.get("temp_max", self.umbrales_actuales["temp_max"]),
                    }
                )

            elif sub == SUB_UMBRALES:
                for clave in self.umbrales_actuales:
                    if clave in datos:
                        try:
                            self.umbrales_actuales[clave] = float(datos[clave])
                        except (TypeError, ValueError):
                            pass

    def _registrar_ambiental(self, ts: float) -> None:
        self.hist_ambiental.append(
            {
                "ts": ts,
                "temp_cruda_c": self._temp_cache.get("temp_cruda_c"),
                "temp_filtrada_c": self._temp_cache.get("temp_filtrada_c"),
                "caudal_lpm": self._caudal_cache.get("caudal_lpm"),
                "pulsos": self._caudal_cache.get("pulsos"),
            }
        )

    def publicar_umbrales(self, nuevos: dict[str, float]) -> None:
        """Publica nuevos umbrales retenidos (QoS 1) hacia el Nodo 2."""
        topic_cfg = topico(SUB_UMBRALES, base=self.base)
        publicar_json(self.cliente, topic_cfg, nuevos, qos=1, retain=True)
        with self.lock:
            self.umbrales_actuales.update(nuevos)

    def snapshot(self) -> dict[str, Any]:
        """Retorna una copia consistente del estado actual para renderizar UI."""
        with self.lock:
            return {
                "estados_nodos": dict(self.estados_nodos),
                "ultima_onda": self.ultima_onda,
                "ultimo_espectro": self.ultimo_espectro,
                "ultima_temp": self.ultima_temp,
                "ultimo_caudal": self.ultimo_caudal,
                "ultimo_control": dict(self.ultimo_control),
                "umbrales": dict(self.umbrales_actuales),
                "hist_ambiental": list(self.hist_ambiental),
                "hist_energia": list(self.hist_energia),
                "hist_disparos": list(self.hist_disparos),
            }


@st.cache_resource
def obtener_estado_hmi(broker: str, puerto: int, base: str) -> EstadoHMI:
    """Crea una única instancia persistente del cliente MQTT en Streamlit."""
    return EstadoHMI(broker=broker, puerto=puerto, base=base)


def renderizar_graficos_vivo(
    onda: dict[str, Any] | None, espectro: dict[str, Any] | None
) -> None:
    """Dibuja la onda cruda vs. filtrada y el espectro FFT en tiempo real."""
    col_izq, col_der = st.columns(2)

    with col_izq:
        st.subheader("Onda Eléctrica: Cruda vs. Fundamental Filtrada")
        if onda and onda.get("t_ms"):
            fig, ax = plt.subplots(figsize=(6.5, 3.6), dpi=110)
            t_ms = np.asarray(onda["t_ms"], dtype=float)
            v_cruda = np.asarray(onda["v_cruda"], dtype=float)
            v_filt = np.asarray(onda["v_filtrada"], dtype=float)
            ax.plot(t_ms, v_cruda, label="Cruda (con armónicos)", color="#C0392B", alpha=0.65, lw=1.2)
            ax.plot(t_ms, v_filt, label="Fundamental 50 Hz (filtfilt)", color="#1F618D", lw=1.8)
            ax.set_xlabel("Tiempo [ms]")
            ax.set_ylabel("Tensión [V]")
            ax.grid(True, linestyle="--", alpha=0.4)
            ax.legend(loc="upper right", fontsize=8)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.info("Esperando paquetes en 'energia/onda' desde el Nodo 1...")

    with col_der:
        st.subheader("Espectro Armónico FFT (0–500 Hz)")
        if espectro and espectro.get("freqs_hz"):
            fig, ax = plt.subplots(figsize=(6.5, 3.6), dpi=110)
            freqs = np.asarray(espectro["freqs_hz"], dtype=float)
            mags = np.asarray(espectro["magnitudes_v"], dtype=float)
            ax.stem(freqs, mags, linefmt="#2E86C1", markerfmt="bo", basefmt=" ")
            ax.axvline(50, color="green", linestyle=":", alpha=0.6, label="50 Hz")
            ax.axvline(150, color="orange", linestyle=":", alpha=0.6, label="150 Hz (3.º)")
            ax.axvline(250, color="red", linestyle=":", alpha=0.6, label="250 Hz (5.º)")
            ax.set_xlim(0, 500)
            ax.set_xlabel("Frecuencia [Hz]")
            ax.set_ylabel("Amplitud pico [V]")
            ax.grid(True, linestyle="--", alpha=0.4)
            ax.legend(loc="upper right", fontsize=8)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.info("Esperando paquetes en 'energia/espectro' desde el Nodo 1...")


def main() -> None:
    """Construye y actualiza la interfaz web supervisoria en Streamlit."""
    st.set_page_config(
        page_title="Estación Telemétrica IIoT — Calidad de Energía",
        layout="wide",
    )

    st.title("Estación Telemétrica IIoT — Calidad de Energía (THD) y Protección Remota")

    # --- Barra lateral: Conexión MQTT y ajuste remoto de umbrales retenidos ---
    st.sidebar.header("Conexión MQTT")
    broker = st.sidebar.text_input("Broker MQTT", value=BROKER_DEFECTO)
    puerto = int(st.sidebar.number_input("Puerto TCP", value=PUERTO_MQTT_DEFECTO, step=1))
    base = st.sidebar.text_input("Prefijo base de tópicos", value=BASE_TOPICO_DEFECTO)

    hmi = obtener_estado_hmi(broker, puerto, base)
    snap = hmi.snapshot()

    st.sidebar.divider()
    st.sidebar.header("Control Remoto de Umbrales (Retenido)")
    umb = snap["umbrales"]

    with st.sidebar.form("form_umbrales"):
        thd_max = st.number_input("THD máximo disparo [%]", 1.0, 50.0, float(umb["thd_max"]), 0.5)
        thd_reset = st.number_input("THD reposición [%]", 0.5, 45.0, float(umb["thd_reset"]), 0.5)
        v_nom = st.number_input("Voltaje nominal [Vrms]", 100.0, 400.0, float(umb["v_nom"]), 1.0)
        v_tol = st.number_input("Tolerancia disparo [±%]", 1.0, 30.0, float(umb["v_tol_pct"]), 0.5)
        v_tol_res = st.number_input("Tolerancia reposición [±%]", 0.5, 25.0, float(umb["v_tol_reset_pct"]), 0.5)
        temp_max = st.number_input("Temperatura disparo [°C]", 20.0, 120.0, float(umb["temp_max"]), 1.0)
        temp_res = st.number_input("Temperatura reposición [°C]", 15.0, 115.0, float(umb["temp_reset"]), 1.0)
        enviar_umb = st.form_submit_button("Actualizar Umbrales en MQTT")

    if enviar_umb:
        nuevos_umb = {
            "thd_max": float(thd_max),
            "thd_reset": float(thd_reset),
            "v_nom": float(v_nom),
            "v_tol_pct": float(v_tol),
            "v_tol_reset_pct": float(v_tol_res),
            "temp_max": float(temp_max),
            "temp_reset": float(temp_res),
        }
        hmi.publicar_umbrales(nuevos_umb)
        st.sidebar.success("Umbrales publicados (QoS 1, retain=True).")

    st.sidebar.divider()
    auto_refresh = st.sidebar.checkbox("Actualización automática en vivo", value=True)
    intervalo_s = st.sidebar.slider("Intervalo de refresco [s]", 0.5, 5.0, 1.0, 0.5)

    # --- 1. Panel de Estado de Nodos (Last Will) ---
    st.subheader("Estado de Nodos en Red (Last Will & Testament)")
    estados = snap["estados_nodos"]
    cols_est = st.columns(max(3, len(estados)))
    for idx, (nombre, est) in enumerate(sorted(estados.items())):
        icono = "🟢 ONLINE" if est == "online" else "🔴 OFFLINE"
        cols_est[idx % len(cols_est)].metric(label=nombre.upper(), value=icono)

    # --- 2. KPIs en Tiempo Real ---
    st.divider()
    esp = snap["ultimo_espectro"] or {}
    tmp = snap["ultima_temp"] or {}
    cau = snap["ultimo_caudal"] or {}
    ctrl = snap["ultimo_control"]

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Vrms Fundamental", f"{esp.get('vrms_v', 0.0):.2f} V")
    k2.metric("THD Total", f"{esp.get('thd_pct', 0.0):.2f} %")
    k3.metric("Temperatura (LM35)", f"{tmp.get('temp_filtrada_c', 0.0):.2f} °C")
    k4.metric("Caudal (INT0)", f"{cau.get('caudal_lpm', 0.0):.2f} L/min")
    k5.metric("Estado Relé", str(ctrl.get("comando", "NORMAL")))
    k6.metric("Tramas Descartadas", str(esp.get("descartadas", 0)))

    if ctrl.get("comando") == "TRIP":
        st.error(f"PROTECCIÓN ACTIVADA (TRIP): {ctrl.get('motivo', '')}")
    elif ctrl.get("comando") == "RESET":
        st.success(f"PROTECCIÓN REPUESTA (RESET): {ctrl.get('motivo', '')}")

    # --- 3. Gráficos en Vivo ---
    st.divider()
    renderizar_graficos_vivo(snap["ultima_onda"], snap["ultimo_espectro"])

    # --- 4. Auditoría Histórica y Exportación ---
    st.divider()
    st.subheader("Auditoría Histórica y Exportación de Reportes")

    df_amb, df_ene, df_disp = construir_dataframes_historicos(
        snap["hist_ambiental"], snap["hist_energia"], snap["hist_disparos"]
    )

    c_tab1, c_tab2 = st.columns(2)
    with c_tab1:
        st.markdown("**Resumen Estadístico (`pandas.groupby`)**")
        v_min = umb["v_nom"] * (1.0 - umb["v_tol_pct"] / 100.0)
        v_max = umb["v_nom"] * (1.0 + umb["v_tol_pct"] / 100.0)
        df_fallas, df_res = resumir_auditoria_pandas(
            df_ene, thd_limite=umb["thd_max"], v_min=v_min, v_max=v_max
        )
        if not df_res.empty:
            st.dataframe(df_res, use_container_width=True)
            st.caption(f"Ventanas fuera de norma detectadas: {len(df_fallas)}")
        else:
            st.info("Aún no hay ventanas acumuladas para calcular el resumen.")

    with c_tab2:
        st.markdown("**Bitácora de Disparos (`control/rele`)**")
        if not df_disp.empty:
            st.dataframe(df_disp[["comando", "motivo"]].tail(10), use_container_width=True)
        else:
            st.info("Sin eventos TRIP/RESET registrados en esta sesión.")

    marca = datetime.now().strftime("%Y%m%d_%H%M%S")
    b1, b2, b3 = st.columns(3)

    with b1:
        xlsx_bytes, _ = exportar_excel_multihoja(df_amb, df_ene, df_disp)
        st.download_button(
            label="Descargar Excel Multi-Hoja (.xlsx)",
            data=xlsx_bytes,
            file_name=f"auditoria_iiot_{marca}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )

    with b2:
        csv_bytes, _ = exportar_csv(df_ene, f"calidad_energia_{marca}.csv")
        st.download_button(
            label="Descargar Calidad de Energía (.csv)",
            data=csv_bytes,
            file_name=f"calidad_energia_{marca}.csv",
            mime="text/csv",
        )

    with b3:
        if st.button("Guardar Panel Comparativo 2x2 en figuras/"):
            onda = snap["ultima_onda"]
            if onda and onda.get("t_ms"):
                ruta_png = DIR_FIGURAS / f"panel_2x2_{marca}.png"
                _, guardada = generar_panel_comparativo(
                    t_ms=np.asarray(onda["t_ms"], dtype=float),
                    v_cruda=np.asarray(onda["v_cruda"], dtype=float),
                    v_filtrada=np.asarray(onda["v_filtrada"], dtype=float),
                    fs=float(onda.get("fs", 1000.0)),
                    thd_pct=esp.get("thd_pct"),
                    vrms_v=esp.get("vrms_v"),
                    ruta_salida=ruta_png,
                )
                st.success(f"Guardado en: {guardada}")
            else:
                st.warning("Espera a recibir al menos una onda antes de guardar la figura.")

    if auto_refresh:
        time.sleep(intervalo_s)
        st.rerun()


if __name__ == "__main__":
    main()