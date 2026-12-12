"""Emulador UART de la estación de campo (Arduino UNO + TL084 + LM35 + INT0).

Permite desarrollar y validar el Nodo 1, Nodo 2 y Nodo 3 sin depender todavía
de Proteus. Soporta transmisión por socket TCP (compatible con pyserial vía
socket://localhost:7777) o por puerto serial virtual (com0com, ej. COM8).
"""

from __future__ import annotations

import argparse
import math
import random
import socket
import sys
import time
from pathlib import Path

import numpy as np
import serial

RUTA_LIBS = Path(__file__).resolve().parent.parent / "libs"
if str(RUTA_LIBS) not in sys.path:
    sys.path.append(str(RUTA_LIBS))

from acondicionamiento import (  # noqa: E402
    CAUDAL_FACTOR_K,
    temperatura_lm35_a_adc,
    voltaje_red_a_adc,
)
from protocolo import MODULO_SEQ, construir_trama  # noqa: E402


class PlantaSimulada:
    """Genera muestras sincronizadas a 1000 Hz y procesa comandos TRIP/RESET."""

    def __init__(
        self,
        fs: float = 1000.0,
        vrms: float = 220.0,
        thd_pct: float = 5.0,
        temp_c: float = 28.0,
        caudal_lpm: float = 12.0,
        tasa_fallas: float = 0.0,
    ) -> None:
        self.fs = fs
        self.vrms = vrms
        self.thd_pct = thd_pct
        self.temp_c = temp_c
        self.caudal_lpm = caudal_lpm
        self.tasa_fallas = tasa_fallas

        self.seq = 0
        self.muestra_idx = 0
        self.pulsos_acum_frac = 0.0
        self.rele_disparado = False

    def procesar_comando(self, linea: str) -> str:
        """Procesa comandos recibidos desde el Nodo 1 (TRIP / RESET / PING)."""
        cmd = linea.strip().upper()
        if cmd == "TRIP":
            self.rele_disparado = True
            print("[EMU] <<< Comando TRIP recibido -> Relé ABIERTO (alarma ON)")
            return "#ACK,TRIP\r\n"
        if cmd == "RESET":
            self.rele_disparado = False
            print("[EMU] <<< Comando RESET recibido -> Relé CERRADO (alarma OFF)")
            return "#ACK,RESET\r\n"
        if cmd == "PING":
            return "#PONG\r\n"
        return f"#ERR,COMANDO_DESCONOCIDO,{cmd}\r\n"

    def generar_lote_tramas(self, n_muestras: int = 20) -> list[bytes]:
        """Genera un lote de tramas ASCII a fs Hz (por defecto 20 ms de señal)."""
        v1_pico = self.vrms * math.sqrt(2.0)
        p_thd = max(0.0, self.thd_pct) / 100.0
        # 80 % de la energía armónica en 150 Hz (3er) y 20 % en 250 Hz (5to)
        v3_pico = p_thd * v1_pico * math.sqrt(0.8)
        v5_pico = p_thd * v1_pico * math.sqrt(0.2)

        dt = 1.0 / self.fs
        pulsos_por_muestra = (self.caudal_lpm * CAUDAL_FACTOR_K) * dt

        tramas: list[bytes] = []
        for _ in range(n_muestras):
            t_s = self.muestra_idx * dt
            t_ms = int(round(t_s * 1000.0))

            v_ac = (
                v1_pico * math.sin(2.0 * math.pi * 50.0 * t_s)
                + v3_pico * math.sin(2.0 * math.pi * 150.0 * t_s)
                + v5_pico * math.sin(2.0 * math.pi * 250.0 * t_s)
                + random.gauss(0.0, 0.4)
            )
            temp_inst = self.temp_c + random.gauss(0.0, 0.15)

            adc_ac = int(np.asarray(voltaje_red_a_adc(v_ac)).item())
            adc_temp = int(np.asarray(temperatura_lm35_a_adc(temp_inst)).item())

            self.pulsos_acum_frac += pulsos_por_muestra
            pulsos_enteros = int(self.pulsos_acum_frac)
            self.pulsos_acum_frac -= pulsos_enteros

            trama = construir_trama(
                seq=self.seq,
                t_ms=t_ms,
                adc_ac=adc_ac,
                adc_temp=adc_temp,
                pulsos=pulsos_enteros,
            )

            # Inyección opcional de corrupción de checksum para pruebas de robustez
            if self.tasa_fallas > 0.0 and random.random() < self.tasa_fallas:
                trama = trama[:-4] + "FF\r\n"

            tramas.append(trama.encode("ascii"))
            self.seq = (self.seq + 1) % MODULO_SEQ
            self.muestra_idx += 1

        return tramas


def ejecutar_modo_socket(planta: PlantaSimulada, host: str, puerto_tcp: int) -> None:
    """Expone el emulador por TCP para abrirlo con socket://localhost:7777."""
    lote_n = 20
    periodo_lote = lote_n / planta.fs

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((host, puerto_tcp))
        srv.listen(1)
        srv.settimeout(1.0)
        print(
            f"[EMU] Escuchando en socket://{host}:{puerto_tcp} | "
            f"fs={planta.fs:.0f} Hz | Vrms={planta.vrms} V | "
            f"THD={planta.thd_pct}% | T={planta.temp_c}°C | "
            f"Fallas={planta.tasa_fallas * 100:.1f}%"
        )
        print("[EMU] Esperando conexión del Nodo 1 (Ctrl+C para detener)...")

        while True:
            try:
                conn, addr = srv.accept()
            except socket.timeout:
                continue

            print(f"[EMU] Cliente conectado desde {addr}. Transmitiendo...")
            conn.setblocking(False)
            buffer_rx = ""
            proximo_t = time.perf_counter()

            with conn:
                conn.sendall(b"# ESTACION_IIOT_EMULADOR_LISTO\r\n")
                while True:
                    # 1. Revisar comandos entrantes sin bloquear
                    try:
                        datos_rx = conn.recv(256)
                        if not datos_rx:
                            print("[EMU] Cliente desconectado. Esperando nuevo cliente...")
                            break
                        buffer_rx += datos_rx.decode("ascii", errors="replace")
                        while "\n" in buffer_rx:
                            linea_cmd, buffer_rx = buffer_rx.split("\n", 1)
                            if linea_cmd.strip():
                                resp = planta.procesar_comando(linea_cmd)
                                conn.sendall(resp.encode("ascii"))
                    except BlockingIOError:
                        pass
                    except OSError:
                        print("[EMU] Conexión cerrada por el cliente.")
                        break

                    # 2. Emitir lote manteniendo el ritmo exacto de fs Hz
                    ahora = time.perf_counter()
                    if ahora >= proximo_t:
                        payload = b"".join(planta.generar_lote_tramas(lote_n))
                        try:
                            conn.sendall(payload)
                        except OSError:
                            print("[EMU] Conexión perdida al transmitir.")
                            break
                        proximo_t += periodo_lote
                        if ahora - proximo_t > 0.5:
                            proximo_t = ahora
                    else:
                        time.sleep(min(0.005, proximo_t - ahora))


def ejecutar_modo_serial(planta: PlantaSimulada, puerto: str, baudios: int) -> None:
    """Emite tramas directamente sobre un puerto virtual com0com (ej. COM8)."""
    lote_n = 20
    periodo_lote = lote_n / planta.fs

    print(
        f"[EMU] Abriendo puerto serial {puerto} a {baudios} bps | "
        f"Vrms={planta.vrms} V | THD={planta.thd_pct}% | T={planta.temp_c}°C"
    )
    with serial.Serial(puerto, baudrate=baudios, timeout=0.0) as ser:
        ser.write(b"# ESTACION_IIOT_EMULADOR_LISTO\r\n")
        buffer_rx = ""
        proximo_t = time.perf_counter()

        while True:
            if ser.in_waiting > 0:
                datos_rx = ser.read(ser.in_waiting)
                buffer_rx += datos_rx.decode("ascii", errors="replace")
                while "\n" in buffer_rx:
                    linea_cmd, buffer_rx = buffer_rx.split("\n", 1)
                    if linea_cmd.strip():
                        resp = planta.procesar_comando(linea_cmd)
                        ser.write(resp.encode("ascii"))

            ahora = time.perf_counter()
            if ahora >= proximo_t:
                payload = b"".join(planta.generar_lote_tramas(lote_n))
                ser.write(payload)
                proximo_t += periodo_lote
                if ahora - proximo_t > 0.5:
                    proximo_t = ahora
            else:
                time.sleep(min(0.005, proximo_t - ahora))


def parsear_argumentos() -> argparse.Namespace:
    """Define los argumentos de línea de comandos del emulador."""
    parser = argparse.ArgumentParser(
        description="Emulador UART de la planta eléctrica y multisensor."
    )
    parser.add_argument(
        "--modo",
        choices=["socket", "serial"],
        default="socket",
        help="Medio de transporte: 'socket' (por defecto) o 'serial' (com0com).",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Host TCP en modo socket.")
    parser.add_argument("--puerto-tcp", type=int, default=7777, help="Puerto TCP.")
    parser.add_argument("--puerto", default="COM8", help="Puerto COM en modo serial.")
    parser.add_argument("--baudios", type=int, default=115200, help="Baud rate UART.")
    parser.add_argument("--fs", type=float, default=1000.0, help="Frecuencia de muestreo [Hz].")
    parser.add_argument("--vrms", type=float, default=220.0, help="Voltaje RMS fundamental [V].")
    parser.add_argument("--thd", type=float, default=5.0, help="Distorsión armónica total [%].")
    parser.add_argument("--temp", type=float, default=28.0, help="Temperatura LM35 [°C].")
    parser.add_argument("--caudal", type=float, default=12.0, help="Caudal simulado [L/min].")
    parser.add_argument(
        "--fallas",
        type=float,
        default=0.0,
        help="Fracción de tramas corruptas (ej. 0.02 para 2%%).",
    )
    return parser.parse_args()


def main() -> None:
    """Punto de entrada principal del emulador."""
    args = parsear_argumentos()
    planta = PlantaSimulada(
        fs=args.fs,
        vrms=args.vrms,
        thd_pct=args.thd,
        temp_c=args.temp,
        caudal_lpm=args.caudal,
        tasa_fallas=args.fallas,
    )
    try:
        if args.modo == "socket":
            ejecutar_modo_socket(planta, args.host, args.puerto_tcp)
        else:
            ejecutar_modo_serial(planta, args.puerto, args.baudios)
    except KeyboardInterrupt:
        print("\n[EMU] Emulador detenido por el usuario.")


if __name__ == "__main__":
    main()