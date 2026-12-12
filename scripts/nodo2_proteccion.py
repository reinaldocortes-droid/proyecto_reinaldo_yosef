"""Nodo 2: Controlador de protección eléctrica y térmica con histéresis.

Se suscribe vía MQTT con comodín de nivel único (+) a las métricas de espectro
y temperatura, además del tópico retenido config/umbrales. Evalúa cada paquete
con libs/proteccion.py y publica órdenes TRIP o RESET con QoS 1 únicamente
cuando ocurre una transición de estado.
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path
from typing import Any

import paho.mqtt.client as mqtt

RUTA_LIBS = Path(__file__).resolve().parent.parent / "libs"
if str(RUTA_LIBS) not in sys.path:
    sys.path.append(str(RUTA_LIBS))

from mqtt_comun import (  # noqa: E402
    SUB_CONTROL,
    SUB_UMBRALES,
    agregar_argumentos_mqtt,
    crear_cliente,
    decodificar_json,
    desconectar_limpio,
    publicar_json,
    topico,
)
from proteccion import ControladorProteccion  # noqa: E402


def parsear_argumentos() -> argparse.Namespace:
    """Define los argumentos CLI del Nodo 2."""
    parser = argparse.ArgumentParser(
        description="Nodo 2: Controlador de protección eléctrica/térmica MQTT."
    )
    agregar_argumentos_mqtt(parser)
    return parser.parse_args()


def main() -> None:
    """Punto de entrada principal del controlador de protección."""
    args = parsear_argumentos()

    # Suscripciones con comodín de nivel único (+) y configuración retenida
    sub_espectro = topico("+/espectro", base=args.base)
    sub_temp = topico("+/temp", base=args.base)
    topic_umbrales = topico(SUB_UMBRALES, base=args.base)
    topic_control = topico(SUB_CONTROL, base=args.base)

    ctrl = ControladorProteccion()
    lock = threading.Lock()
    estado_mediciones: dict[str, float | None] = {
        "thd": None,
        "vrms": None,
        "temp": None,
    }

    def _on_message(
        client: mqtt.Client, _userdata: Any, msg: mqtt.MQTTMessage
    ) -> None:
        datos = decodificar_json(msg.payload)
        if datos is None:
            return

        with lock:
            # 1. Actualización en caliente de umbrales retenidos
            if msg.topic == topic_umbrales:
                nuevos = ctrl.actualizar_umbrales(datos)
                print(f"[NODO2:CFG] Umbrales actualizados: {nuevos}")
                return

            # 2. Telemetría de calidad de energía (energia/espectro)
            if msg.topic.endswith("/espectro"):
                if "thd_pct" in datos:
                    estado_mediciones["thd"] = float(datos["thd_pct"])
                if "vrms_v" in datos:
                    estado_mediciones["vrms"] = float(datos["vrms_v"])

            # 3. Telemetría térmica (ambiente/temp)
            elif msg.topic.endswith("/temp"):
                if "temp_filtrada_c" in datos:
                    estado_mediciones["temp"] = float(datos["temp_filtrada_c"])
                elif "temp_cruda_c" in datos:
                    estado_mediciones["temp"] = float(datos["temp_cruda_c"])
            else:
                return

            # 4. Evaluar lógica de protección con histéresis
            accion = ctrl.evaluar(
                thd=estado_mediciones["thd"],
                vrms=estado_mediciones["vrms"],
                temp=estado_mediciones["temp"],
            )

        if accion is not None:
            payload = {
                "comando": accion["comando"],
                "motivo": accion["motivo"],
                "ts": round(time.time(), 3),
                "umbrales": accion["umbrales"],
            }
            publicar_json(client, topic_control, payload, qos=1, retain=False)
            print(
                f"[NODO2:ACT] >>> Publicado {accion['comando']} en '{topic_control}' | "
                f"Motivo: {accion['motivo']}"
            )

    cliente = crear_cliente(
        nombre_nodo="nodo2",
        base=args.base,
        suscripciones=[
            (sub_espectro, 1),
            (sub_temp, 1),
            (topic_umbrales, 1),
        ],
        on_message=_on_message,
    )

    try:
        cliente.connect(args.broker, args.puerto_mqtt, keepalive=30)
        cliente.loop_start()
        print(
            f"[NODO2] Protección activa | broker={args.broker} | "
            f"base='{args.base}' | umbrales={ctrl.obtener_umbrales()} "
            f"(Ctrl+C para salir)"
        )
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n[NODO2] Deteniendo por solicitud del usuario...")
    finally:
        desconectar_limpio(cliente, "nodo2", base=args.base)
        print("[NODO2] Cierre limpio completado.")


if __name__ == "__main__":
    main()