"""Nodo 1: Adquisición serial determinista, curación/DSP y puente MQTT <-> UART.

Arquitectura productor-consumidor:
- Hilo productor (pyserial): lee líneas ASCII, valida con libs/protocolo.py,
  contabiliza tramas descartadas/perdidas y encola registros válidos.
- Hilo consumidor (principal): acumula ventanas de N=200 muestras, ejecuta
  libs/dsp.py y publica telemetría JSON en MQTT.
- Callback MQTT (control/rele): reenvía órdenes TRIP/RESET al enlace serial
  protegido con threading.Lock.
"""

from __future__ import annotations

import argparse
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import paho.mqtt.client as mqtt
import serial

RUTA_LIBS = Path(__file__).resolve().parent.parent / "libs"
if str(RUTA_LIBS) not in sys.path:
    sys.path.append(str(RUTA_LIBS))

from dsp import FS_NOMINAL_HZ, N_VENTANA_DEFECTO, procesar_ventana_completa  # noqa: E402
from mqtt_comun import (  # noqa: E402
    SUB_CAUDAL,
    SUB_CONTROL,
    SUB_ESPECTRO,
    SUB_ONDA,
    SUB_TEMP,
    agregar_argumentos_mqtt,
    crear_cliente,
    decodificar_json,
    desconectar_limpio,
    publicar_json,
    topico,
)
from protocolo import TramaInvalida, calcular_perdidas, parsear_trama  # noqa: E402


class EstadisticasEnlace:
    """Contadores thread-safe de calidad del enlace serial."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.validas: int = 0
        self.descartadas: int = 0
        self.perdidas: int = 0

    def registrar_valida(self, perdidas_trama: int) -> None:
        with self._lock:
            self.validas += 1
            self.perdidas += perdidas_trama

    def registrar_descartada(self) -> None:
        with self._lock:
            self.descartadas += 1

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return {
                "validas": self.validas,
                "descartadas": self.descartadas,
                "perdidas": self.perdidas,
            }


def hilo_lector_serial(
    ser: serial.SerialBase,
    cola: queue.Queue[dict[str, int]],
    stats: EstadisticasEnlace,
    detener: threading.Event,
) -> None:
    """Hilo productor: lee tramas seriales continuamente sin bloquear el DSP."""
    seq_prev: int | None = None

    while not detener.is_set():
        try:
            crudo = ser.readline()
        except serial.SerialException as err:
            if not detener.is_set():
                print(f"[NODO1:SERIAL] Error de lectura: {err}")
                time.sleep(0.2)
            continue

        if not crudo:
            continue

        linea = crudo.decode("ascii", errors="replace").strip()
        if not linea:
            continue

        # Mensajes informativos / ACKs del MCU comienzan con '#'
        if linea.startswith("#"):
            print(f"[NODO1:MCU] {linea}")
            continue

        try:
            reg = parsear_trama(linea)
        except TramaInvalida:
            stats.registrar_descartada()
            continue

        perdidas = calcular_perdidas(reg["seq"], seq_prev)
        seq_prev = reg["seq"]
        stats.registrar_valida(perdidas)

        try:
            cola.put_nowait(reg)
        except queue.Full:
            # Si la cola se satura, descarta el elemento más antiguo
            try:
                cola.get_nowait()
                cola.put_nowait(reg)
            except queue.Empty:
                pass


def parsear_argumentos() -> argparse.Namespace:
    """Define los argumentos CLI del Nodo 1."""
    parser = argparse.ArgumentParser(
        description="Nodo 1: Adquisición serial, motor DSP y puente MQTT."
    )
    agregar_argumentos_mqtt(parser)
    parser.add_argument(
        "--puerto",
        default="socket://localhost:7777",
        help="Puerto serial o URL pyserial (ej. COM9 o socket://localhost:7777).",
    )
    parser.add_argument(
        "--baudios",
        type=int,
        default=115200,
        help="Velocidad UART en baudios (por defecto: 115200).",
    )
    parser.add_argument(
        "--fs",
        type=float,
        default=FS_NOMINAL_HZ,
        help=f"Frecuencia de muestreo nominal [Hz] (por defecto: {FS_NOMINAL_HZ}).",
    )
    parser.add_argument(
        "--ventana",
        type=int,
        default=N_VENTANA_DEFECTO,
        help=f"Cantidad de muestras por ventana DSP (por defecto: {N_VENTANA_DEFECTO}).",
    )
    parser.add_argument(
        "--publicar-cada",
        type=float,
        default=0.5,
        help="Intervalo mínimo [s] entre publicaciones MQTT (por defecto: 0.5 s).",
    )
    return parser.parse_args()


def main() -> None:
    """Bucle principal del Nodo 1 (productor serial + consumidor DSP + MQTT)."""
    args = parsear_argumentos()

    topic_onda = topico(SUB_ONDA, base=args.base)
    topic_espectro = topico(SUB_ESPECTRO, base=args.base)
    topic_temp = topico(SUB_TEMP, base=args.base)
    topic_caudal = topico(SUB_CAUDAL, base=args.base)
    topic_control = topico(SUB_CONTROL, base=args.base)

    serial_tx_lock = threading.Lock()
    detener = threading.Event()
    cola: queue.Queue[dict[str, int]] = queue.Queue(maxsize=4000)
    stats = EstadisticasEnlace()

    print(f"[NODO1] Abriendo enlace serial: {args.puerto} ({args.baudios} bps)...")
    ser = serial.serial_for_url(args.puerto, baudrate=args.baudios, timeout=1.0)

    def _on_message(
        _client: mqtt.Client, _userdata: Any, msg: mqtt.MQTTMessage
    ) -> None:
        if msg.topic != topic_control:
            return
        datos = decodificar_json(msg.payload)
        if not datos:
            return
        cmd = str(datos.get("comando", "")).strip().upper()
        if cmd not in ("TRIP", "RESET"):
            print(f"[NODO1:CTRL] Comando ignorado: {cmd!r}")
            return
        motivo = datos.get("motivo", "")
        with serial_tx_lock:
            try:
                ser.write(f"{cmd}\r\n".encode("ascii"))
                ser.flush()
                print(f"[NODO1:CTRL] >>> Reenviado '{cmd}' al MCU ({motivo})")
            except serial.SerialException as err:
                print(f"[NODO1:CTRL] Error escribiendo comando al serial: {err}")

    cliente = crear_cliente(
        nombre_nodo="nodo1",
        base=args.base,
        suscripciones=[(topic_control, 1)],
        on_message=_on_message,
    )

    hilo: threading.Thread | None = None
    try:
        # Espera de reinicio DTR (Arduino UNO) y limpieza de basura inicial
        time.sleep(2.0)
        ser.reset_input_buffer()

        cliente.connect(args.broker, args.puerto_mqtt, keepalive=30)
        cliente.loop_start()

        hilo = threading.Thread(
            target=hilo_lector_serial,
            args=(ser, cola, stats, detener),
            daemon=True,
        )
        hilo.start()
        print(
            f"[NODO1] Adquisición activa | ventana={args.ventana} muestras | "
            f"broker={args.broker} | base='{args.base}' (Ctrl+C para salir)"
        )

        buffer_ventana: list[dict[str, int]] = []
        ultima_pub = 0.0

        while True:
            try:
                reg = cola.get(timeout=0.5)
            except queue.Empty:
                continue

            buffer_ventana.append(reg)
            if len(buffer_ventana) < args.ventana:
                continue

            ventana = buffer_ventana[: args.ventana]
            buffer_ventana = buffer_ventana[args.ventana :]

            ahora = time.perf_counter()
            if (ahora - ultima_pub) < args.publicar_cada:
                continue
            ultima_pub = ahora

            try:
                res = procesar_ventana_completa(ventana, fs=args.fs)
            except Exception as err:
                print(f"[NODO1:DSP] Error procesando ventana: {err}")
                continue

            ts_now = round(time.time(), 3)
            st = stats.snapshot()
            cur = res["curacion"]

            v_cruda = np.asarray(res["v_cruda"], dtype=float)
            v_filtrada = np.asarray(res["v_filtrada"], dtype=float)
            t_rel_ms = np.arange(len(v_cruda), dtype=float) * (1000.0 / args.fs)

            # 1. Forma de onda (QoS 0, no retenido)
            publicar_json(
                cliente,
                topic_onda,
                {
                    "ts": ts_now,
                    "fs": args.fs,
                    "t_ms": np.round(t_rel_ms, 2).tolist(),
                    "v_cruda": np.round(v_cruda, 2).tolist(),
                    "v_filtrada": np.round(v_filtrada, 2).tolist(),
                },
                qos=0,
                retain=False,
            )

            # 2. Espectro FFT y calidad de energía (QoS 1, no retenido)
            freqs = np.asarray(res["freqs_hz"], dtype=float)
            mags = np.asarray(res["magnitudes_v"], dtype=float)
            armonicos = {
                str(k): round(float(v), 2)
                for k, v in res["armonicos_v"].items()
            }
            publicar_json(
                cliente,
                topic_espectro,
                {
                    "ts": ts_now,
                    "vrms_v": round(float(res["vrms_v"]), 2),
                    "vrms_fft_v": round(float(res["vrms_fft_v"]), 2),
                    "thd_pct": round(float(res["thd_pct"]), 2),
                    "freqs_hz": np.round(freqs, 1).tolist(),
                    "magnitudes_v": np.round(mags, 2).tolist(),
                    "armonicos_v": armonicos,
                    "descartadas": st["descartadas"],
                    "perdidas": st["perdidas"],
                    "validas": st["validas"],
                    "nulos_interpolados": int(cur["nulos_interpolados"]),
                },
                qos=1,
                retain=False,
            )

            # 3. Temperatura (QoS 1, no retenido)
            temp_cruda = float(res["df_lento"]["temp_c"].mean())
            publicar_json(
                cliente,
                topic_temp,
                {
                    "ts": ts_now,
                    "temp_cruda_c": round(temp_cruda, 2),
                    "temp_filtrada_c": round(float(res["temp_c"]), 2),
                },
                qos=1,
                retain=False,
            )

            # 4. Caudal (QoS 1, no retenido)
            pulsos_ventana = int(res["df_lento"]["pulsos"].sum())
            publicar_json(
                cliente,
                topic_caudal,
                {
                    "ts": ts_now,
                    "caudal_lpm": round(float(res["caudal_lpm"]), 2),
                    "pulsos": pulsos_ventana,
                },
                qos=1,
                retain=False,
            )

            print(
                f"[NODO1] Vrms={res['vrms_v']:6.2f} V | THD={res['thd_pct']:5.2f} % | "
                f"T={res['temp_c']:5.2f} °C | Q={res['caudal_lpm']:5.2f} L/min | "
                f"ok={st['validas']} desc={st['descartadas']} perd={st['perdidas']}"
            )

    except KeyboardInterrupt:
        print("\n[NODO1] Deteniendo por solicitud del usuario...")
    finally:
        detener.set()
        if hilo is not None:
            hilo.join(timeout=2.0)
        try:
            ser.close()
        except Exception:
            pass
        desconectar_limpio(cliente, "nodo1", base=args.base)
        print("[NODO1] Cierre limpio completado.")


if __name__ == "__main__":
    main()